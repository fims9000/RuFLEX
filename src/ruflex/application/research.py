"""Research Studio: orchestration of canonical training, analysis and evidence.

The existing Job/LocalExecutor persist a saved plan and references to its results.
The model artifacts, split, metrics and evidence remain owned by existing services.
There is no alternate trainer and no implicit test evaluation or automatic refit.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from statistics import mean, stdev
from threading import RLock
from uuid import UUID
import csv
import json
import math
import tempfile
import zipfile

import numpy as np

from ruflex.application import training as tr
from ruflex.application.artifacts import ArtifactMetadata, ArtifactRef, ArtifactStore
from ruflex.application.datasets import load_dataset_contract, load_dataset_frame, load_split_contract, load_frozen_transform_pipeline_contract, row_identity
from ruflex.application.jobs import Job, JobStatus, list_jobs, load_job, persist_job
from ruflex.domain.research import ResearchPlanInput
from ruflex.domain.training import TrainingStudy
from ruflex.runtime.backends import resolve_execution_backend
from ruflex.runtime.registry import builtin_runtime_registry

KIND = "research_experiment"
METRICS = ("mae", "mse", "rmse", "r2")
BINARY_METRICS = ("accuracy", "precision", "recall", "f1")

def _metrics(task):
    return BINARY_METRICS if task == "binary_classification" else METRICS
_lock = RLock()


def _now():
    return datetime.now(timezone.utc)


def _plan(job):
    return ResearchPlanInput.model_validate(job.request["plan"])


def _cells(job):
    return [(f"{index}:{seed}", index, variant, seed)
            for index, variant in enumerate(_plan(job).variants) for seed in variant.seeds]


def _load(root, job_id):
    job = load_job(root, job_id)
    if job.kind != KIND or job.job_id != job_id:
        raise ValueError("Not a Research Studio experiment.")
    _plan(job)
    return job


def _binding(root, job):
    contract = load_dataset_contract(root)
    split = load_split_contract(root, _plan(job).split_id)
    if contract.model_dump(mode="json") != job.request["dataset"] or split.split_identity != job.request["split_identity"]:
        raise tr.TrainingError("The experiment dataset or split changed. Reopen its original DatasetContract.")
    return contract, split


def save_experiment(root: Path, plan: ResearchPlanInput) -> Job:
    contract = load_dataset_contract(root)
    tr._ensure_validation_policy_selection_open(root)
    if contract.task != "regression" and not (contract.task == "binary_classification" and all(v.model_kind == "flat_neuro_fuzzy" for v in plan.variants)):
        raise ValueError("Research Studio supports regression and binary Flat NF; other tasks remain in Training.")
    split = load_split_contract(root, plan.split_id)
    if any(not split.role_source_rows[role] for role in ("train", "validation", "test")):
        raise ValueError("Research Studio requires non-empty TRAIN, VALIDATION and TEST roles.")
    if split.group_column and split.group_column in contract.feature_columns:
        raise ValueError("Exclude the GROUP identity column from input features before saving the plan.")
    registry = builtin_runtime_registry()
    plan = plan.model_copy(deep=True)
    for variant in plan.variants:
        adapter = (registry.resolve_model_adapter(variant.adapter_key, version=variant.adapter_version)
                   if variant.adapter_key else registry.resolve_training_model_kind(variant.model_kind))
        if not adapter.descriptor.available or not adapter.descriptor.supports_model_kind_task(variant.model_kind, contract.task):
            raise ValueError(f"Adapter is unavailable for {variant.model_kind} {contract.task}.")
        variant.adapter_key = adapter.descriptor.identity.key
        variant.adapter_version = adapter.descriptor.identity.version
        if variant.model_kind == "deep_fuzzy_feature_learning":
            from ruflex.runtime.deep_nf import effective_parameters
            import pandas as pd
            effective_parameters(variant.fit_parameters(), len(contract.feature_columns))
            frame = load_dataset_frame(root)
            if any(not pd.api.types.is_numeric_dtype(frame[name]) for name in contract.feature_columns):
                raise ValueError(f"{variant.name}: Deep v1 supports numeric features only.")
        elif variant.rule_generation_mode == "prototype_coverage":
            required = math.ceil(len(contract.feature_columns) / 2)
            if variant.max_rules < required:
                raise ValueError(f"{variant.name}: full coverage needs at least {required} rules for {len(contract.feature_columns)} features (arity <= 2).")
    descriptor, _ = resolve_execution_backend()
    job = Job(kind=KIND, message="Saved plan; no fits started.", request={
        "schema_version": 1, "plan": plan.model_dump(mode="json"),
        "dataset": contract.model_dump(mode="json"), "split_identity": split.split_identity,
        "split_counts": {role: len(rows) for role, rows in split.role_source_rows.items()},
        "split_family": split.family, "split_seed": split.split_seed,
        "group_column": split.group_column,
    }, execution_backend_key=descriptor.identity.key, execution_backend_version=descriptor.identity.version,
        execution_backend_provider=descriptor.identity.provider)
    with _lock:
        return persist_job(root, job)


def list_experiments(root: Path):
    with _lock:
        jobs = list_jobs(root, kind=KIND)
        for job in jobs:
            _, backend = resolve_execution_backend(job.execution_backend_key)
            state, _ = test_access_state(root, job, active=backend.is_active(project_root=root, job_id=job.job_id))
            if state:
                job.output["final_test_state"] = state
        return jobs


def _save(root, job):
    with _lock:
        return persist_job(root, job)


def _variant_study(root, job, index, variant, runs):
    # The canonical Study requires >=3 independent seeds. Smaller plans retain
    # their TrainingRuns without inventing a statistically meaningless Study.
    if len(runs) < 3 or len(runs) != len(variant.seeds):
        return
    metric = "f1" if runs[0].task == "binary_classification" else "rmse"
    selected, value, rule = tr._select_study_run([(r, r.validation_metrics.get(metric)) for r in runs], metric)
    study = TrainingStudy(name=f"{_plan(job).name} / {variant.name}", model_kind=variant.model_kind,
        task=runs[0].task, selection_metric=metric, selection_rule=rule, seed_runs=runs,
        selected_run_id=selected.run_id, selection_reason=f"Predeclared validation {metric.upper()} = {value:.6g}; tie: lowest training seed. All matrix runs remain in the comparison.",
        randomness_protocol="TRAINING_VARIABILITY", split_seed=runs[0].split_seed,
        training_seeds=[int(r.training_seed) for r in runs], adapter_key=selected.adapter_key,
        adapter_version=selected.adapter_version, adapter_provider=selected.adapter_provider,
        runtime_capability_snapshot_hash=selected.runtime_capability_snapshot_hash)
    tr._atomic_write_text(tr._studies_root(root) / f"{study.study_id}.json", study.model_dump_json(indent=2))
    tr._atomic_write_text(tr._studies_root(root) / "active-study.json", json.dumps({"study_id": str(study.study_id)}))
    job.output[f"study:{index}"] = str(study.study_id)
    _save(root, job)


def _execute(root, job):
    all_runs = []
    per_variant = defaultdict(list)
    cells = _cells(job)
    try:
        for ordinal, (key, index, variant, seed) in enumerate(cells):
            job.output[f"{key}:state"] = "RUNNING"
            job.message = f"{variant.name} / seed {seed} ({ordinal + 1}/{len(cells)})"
            _save(root, job)
            try:
                contract, split = _binding(root, job)
                run = tr.train_model(root, model_kind=variant.model_kind, adapter_key=variant.adapter_key,
                    adapter_version=variant.adapter_version, split_seed=split.split_seed, training_seed=seed,
                    split_contract_id=str(split.split_id), validation_fraction=split.validation_fraction,
                    test_fraction=split.test_fraction, normalization=_plan(job).normalization, **variant.fit_parameters())
                # Record the saved native run immediately, even if subsequent evaluation fails.
                job.output[f"{key}:run"] = str(run.run_id)
                _save(root, job)
                if run.dataset_fingerprint != contract.dataset_fingerprint or run.split.split_identity != split.split_identity:
                    raise tr.TrainingError("TrainingRun does not match the saved experiment protocol.")
                if len(variant.seeds) >= 3:
                    run.randomness_protocol = "TRAINING_VARIABILITY"
                    tr.persist_training_run(root, run)
                evaluation = tr.create_validation_evaluation(root, run.run_id)
                job.output[f"{key}:evaluation"] = str(evaluation.evaluation_id)
                job.output[f"{key}:state"] = "SUCCEEDED"
                all_runs.append(run)
                per_variant[index].append(run)
            except Exception as error:
                job.output[f"{key}:state"] = "FAILED"
                job.output[f"{key}:error"] = str(error)
            job.progress = (ordinal + 1) / len(cells)
            _save(root, job)
        for index, variant in enumerate(_plan(job).variants):
            try:
                _variant_study(root, job, index, variant, per_variant[index])
            except Exception as error:
                job.output[f"study_error:{index}"] = str(error)
        if len(all_runs) >= 2:
            try:
                comparison = tr.create_validation_comparison(root, [r.run_id for r in all_runs])
                job.output["comparison_id"] = str(comparison.comparison_id)
            except Exception as error:
                job.output["comparison_error"] = str(error)
        job.status = JobStatus.SUCCEEDED if len(all_runs) == len(cells) else JobStatus.FAILED
        job.message = f"{len(all_runs)}/{len(cells)} fits and validation evaluations saved."
    except Exception as error:
        job.status = JobStatus.FAILED
        job.error = str(error)
    finally:
        job.finished_at = _now()
        _save(root, job)


def start_experiment(root: Path, job_id: UUID) -> Job:
    with _lock:
        job = _load(root, job_id)
        if job.status != JobStatus.QUEUED:
            raise ValueError("The frozen plan has already been started; no automatic refits.")
        _binding(root, job)
        tr._ensure_validation_policy_selection_open(root)
        _, backend = resolve_execution_backend(job.execution_backend_key)
        if any(other.status == JobStatus.RUNNING and backend.is_active(project_root=root, job_id=other.job_id)
               for other in list_jobs(root, kind=KIND)):
            raise ValueError("Another Research Studio experiment is running in this project.")
        job.status = JobStatus.RUNNING
        job.started_at = _now()
        persist_job(root, job)
        if not backend.submit(project_root=root, job_id=job_id, operation=lambda: _execute(root, job)):
            raise ValueError("Experiment already active.")
        return job.model_copy(deep=True)


def _resolve_cell(root, job, key):
    if key not in {cell[0] for cell in _cells(job)}:
        raise ValueError("Unknown experiment cell.")
    run = tr.load_training_run(root, UUID(job.output[f"{key}:run"]))
    if (run.run_id != UUID(job.output[f"{key}:run"]) or run.dataset_fingerprint != job.request["dataset"]["dataset_fingerprint"]
        or run.split.split_identity != job.request["split_identity"]):
        raise ValueError("Experiment TrainingRun identity mismatch.")
    if not tr.verify_training_model_artifact(root, run):
        raise ValueError("TrainingRun model artifact is missing or damaged.")
    _, _, variant, seed = next(c for c in _cells(job) if c[0] == key)
    if run.model_kind != variant.model_kind or run.training_seed != seed or run.adapter_key != variant.adapter_key or run.adapter_version != variant.adapter_version:
        raise ValueError("Experiment TrainingRun does not match the frozen variant.")
    # Same-kind/seed variants are not interchangeable. Bind the full frozen
    # request (including normalization and adapter), then the fitted transform.
    plan = _plan(job)
    from ruflex.runtime.compatibility import resolve_run_adapter
    resolve_run_adapter(run)
    declared = run.declared_training_config or {}
    params = declared.get("parameters", {})
    expected = {**variant.fit_parameters(), "normalization": plan.normalization,
                "split_contract_id": str(plan.split_id), "split_seed": job.request["split_seed"], "training_seed": seed}
    if variant.model_kind == "flat_neuro_fuzzy":
        # Prior plans and runs did not persist membership_kind; Gaussian was the sole option.
        from ruflex.models.flat_nf.membership import validate_run_membership
        validate_run_membership(run)
        params = {"membership_kind": "gaussian", **params}
    if (declared.get("model_kind") != variant.model_kind or declared.get("adapter_key") != variant.adapter_key
        or declared.get("adapter_version") != variant.adapter_version
        or any(k not in params or params[k] != value for k, value in expected.items())
        or run.normalization.get("mode") != plan.normalization
        or run.task != job.request["dataset"]["task"] or run.target != job.request["dataset"]["target"]
        or run.split.split_contract_id != str(plan.split_id)
        or run.feature_columns != job.request["dataset"]["feature_columns"]
        or run.dataset_artifact_sha256 != job.request["dataset"]["source_artifact_sha256"]
        or run.split_seed != job.request["split_seed"]):
        raise ValueError("Experiment TrainingRun configuration does not match the frozen variant.")
    if run.model_kind == "deep_fuzzy_feature_learning":
        from ruflex.runtime.deep_nf import effective_parameters
        if (run.model_spec.get("effective_parameters") != effective_parameters(variant.fit_parameters(), len(run.feature_columns))
            or run.model_spec.get("fit_binding") != {"split_identity": run.split.split_identity, "split_seed": run.split_seed,
                "training_seed": run.training_seed, "preprocessing_identity": run.preprocessing_artifact_sha256}):
            raise ValueError("Deep effective fit configuration does not match the frozen variant.")
    if run.model_kind == "flat_neuro_fuzzy" and run.model_spec["feature_block"].get("rule_generation_mode", "prototype") != variant.rule_generation_mode:
        raise ValueError("FNF rule generation does not match the frozen variant.")
    if not run.transform_pipeline_id or not run.preprocessing_artifact_sha256:
        raise ValueError("Experiment TrainingRun is missing its fitted transform.")
    pipeline = load_frozen_transform_pipeline_contract(root, run.transform_pipeline_id, dataset_fingerprint=run.dataset_fingerprint)
    if (pipeline.split_contract_id != str(plan.split_id) or pipeline.feature_order != run.feature_columns
        or pipeline.preprocessing_artifact_sha256 != run.preprocessing_artifact_sha256):
        raise ValueError("Experiment fitted transform does not match the frozen variant.")
    with ArtifactStore(root).open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as handle:
        preprocessor = json.load(handle)
    if (preprocessor.get("dataset_fingerprint") != run.dataset_fingerprint
        or preprocessor.get("dataset_artifact_sha256") != run.dataset_artifact_sha256
        or preprocessor.get("feature_columns") != run.feature_columns
        or preprocessor.get("normalization") != run.normalization or preprocessor.get("fit_scope") != "train_only"):
        raise ValueError("Experiment preprocessing artifact does not match the frozen TrainingRun.")
    evaluation = tr.load_validation_evaluation(root, UUID(job.output[f"{key}:evaluation"])) if f"{key}:evaluation" in job.output else None
    if evaluation and (evaluation.evaluation_id != UUID(job.output[f"{key}:evaluation"])
        or evaluation.run_id != run.run_id or evaluation.model_artifact_sha256 != run.model_artifact_sha256
        or evaluation.dataset_fingerprint != run.dataset_fingerprint or evaluation.dataset_artifact_sha256 != run.dataset_artifact_sha256
        or evaluation.preprocessing_artifact_sha256 != run.preprocessing_artifact_sha256
        or evaluation.preprocessing_identity != tr._stable_identity("preprocessing", run.normalization)
        or evaluation.metrics != run.validation_metrics or evaluation.prediction_preview != run.prediction_preview):
        raise ValueError("Experiment ValidationEvaluation identity mismatch.")
    final = tr.load_final_test_evaluation(root, UUID(job.output[f"{key}:final"])) if f"{key}:final" in job.output else None
    if final and (not evaluation or final.final_test_id != UUID(job.output[f"{key}:final"])
        or final.run_id != run.run_id or final.evaluation_id != evaluation.evaluation_id or final.model_artifact_sha256 != run.model_artifact_sha256
        or final.dataset_fingerprint != run.dataset_fingerprint or final.dataset_artifact_sha256 != run.dataset_artifact_sha256
        or final.task != run.task or final.target != run.target or final.model_kind != run.model_kind
        or final.preprocessing_artifact_sha256 != run.preprocessing_artifact_sha256
        or final.preprocessing_identity != tr._stable_identity("preprocessing", run.normalization)):
        raise ValueError("Experiment FinalTestEvaluation identity mismatch.")
    return run, evaluation, final


def _group_metrics(frame, group_column, rows):
    if not group_column:
        return [], None
    values = defaultdict(list)
    for row in rows:
        if row.source_row is None:
            raise ValueError("Group metric requires source-row identity.")
        values[str(frame.loc[row.source_row, group_column])].append(float(row.prediction - row.target))
    groups = [{"group": group, "count": len(errors), "mae": mean(abs(v) for v in errors),
               "mse": mean(v * v for v in errors), "rmse": math.sqrt(mean(v * v for v in errors))}
              for group, errors in sorted(values.items())]
    return groups, math.sqrt(mean(g["mse"] for g in groups)) if groups else None


def test_access_state(root: Path, job: Job, *, active: bool) -> tuple[str | None, bool]:
    """The durable access marker is authoritative even in the crash window
    between recording access and persisting job output. No automatic resume.
    The returned state is a read-time projection, not a rewrite of history.
    """
    fingerprint = job.request["dataset"]["dataset_fingerprint"]
    marker = tr._research_access_path(root, fingerprint)
    stored = job.output.get("final_test_state")
    if not marker.exists():
        if stored or any(k.endswith(":final") for k in job.output):
            raise ValueError("Research TEST state has no durable access marker.")
        # Ordinary Analysis retains its immutable FinalTestEvaluation after
        # removing the temporary access marker. It still closes Research.
        for path in (root / "analyses" / "final-tests").glob("*.json"):
            try:
                final_id = UUID(path.stem)
            except ValueError:
                continue
            if tr.load_final_test_evaluation(root, final_id).dataset_fingerprint == fingerprint:
                return "LOCKED_BY_OTHER_EXPERIMENT", False
        return None, False
    access = json.loads(marker.read_text(encoding="utf-8"))
    if access.get("dataset_fingerprint") != fingerprint or not access.get("experiment_id"):
        raise ValueError("Research TEST access marker identity mismatch.")
    if access["experiment_id"] != str(job.job_id):
        if stored or any(k.endswith(":final") for k in job.output):
            raise ValueError("Research TEST access belongs to another experiment.")
        return "LOCKED_BY_OTHER_EXPERIMENT", False
    keys = [key for key, *_ in _cells(job) if job.output.get(f"{key}:state") == "SUCCEEDED"]
    expected = [job.output[f"{key}:evaluation"] for key in keys]
    if not expected or len(set(expected)) != len(expected) or access.get("evaluation_ids") != expected:
        raise ValueError("Research TEST marker does not bind the frozen validation matrix.")
    threshold_ids = access.get("threshold_ids", {})
    binary = job.request["dataset"]["task"] == "binary_classification"
    if (not isinstance(threshold_ids, dict) or set(threshold_ids) != (set(expected) if binary else set())):
        raise ValueError("Research TEST marker does not bind the frozen threshold policies.")
    for ev_id, threshold_id in threshold_ids.items():
        policy = tr.load_decision_threshold(root, UUID(threshold_id))
        if str(policy.evaluation_id) != ev_id or policy.created_at > datetime.fromisoformat(access["opened_at"]) or policy.probability_source != "raw":
            raise ValueError("Research threshold policy is outside the frozen matrix.")
    for key, ev_id in zip(keys, expected, strict=True):
        if f"{key}:final" in job.output:
            final = tr.load_final_test_evaluation(root, UUID(job.output[f"{key}:final"]))
            if (None if final.threshold_id is None else str(final.threshold_id)) != threshold_ids.get(ev_id):
                raise ValueError("Saved TEST threshold does not match the frozen matrix.")
    # A worker may have persisted the native result immediately before its
    # job receipt failed. Recover only exact, already saved objects on read;
    # never run inference or manufacture missing metrics. Do not repair files
    # from a read-only request or mutate an active worker's snapshot.
    if not active and any(f"{key}:final" not in job.output for key in keys):
        opened = datetime.fromisoformat(access["opened_at"])
        candidates = {}
        for path in (root / "analyses" / "final-tests").glob("*.json"):
            try:
                final_id = UUID(path.stem)
            except ValueError:
                continue
            final = tr.load_final_test_evaluation(root, final_id)
            if final.dataset_fingerprint != fingerprint or str(final.evaluation_id) not in expected:
                continue
            if (final.created_at < opened or final.policy_frozen_at is None or final.policy_frozen_at > opened
                    or any(v is not None for v in (final.calibration_id, final.selective_policy_id, final.stability_gate_policy_id))
                    or (None if final.threshold_id is None else str(final.threshold_id)) != threshold_ids.get(str(final.evaluation_id))):
                raise ValueError("Saved TEST result is outside the frozen matrix access.")
            key = keys[expected.index(str(final.evaluation_id))]
            if key in candidates:
                raise ValueError("Multiple saved TEST results for a frozen matrix cell.")
            candidates[key] = str(final.final_test_id)
        for key, final_id in candidates.items():
            if f"{key}:final" in job.output and job.output[f"{key}:final"] != final_id:
                raise ValueError("Saved TEST result disagrees with its job receipt.")
            job.output[f"{key}:final"] = final_id
            _resolve_cell(root, job, key)
    completed = sum(f"{key}:final" in job.output for key in keys)
    if completed == len(keys):
        return "USED", False
    if active:
        return "RUNNING", False
    # Even if the worker crashed before persisting RUNNING, the marker closes
    # the boundary. Never construct missing FinalTestEvaluation objects.
    return "USED_PARTIAL", stored not in {"USED_PARTIAL"}


def experiment_view(root: Path, job_id: UUID):
    with _lock:
        job = _load(root, job_id)
    _, backend = resolve_execution_backend(job.execution_backend_key)
    # Do not silently resume after interruption. Already saved runs remain available.
    active = backend.is_active(project_root=root, job_id=job_id)
    test_state, test_interrupted = test_access_state(root, job, active=active)
    cells = []
    for key, index, variant, seed in _cells(job):
        row = {"key": key, "variant_index": index, "name": variant.name, "model_kind": variant.model_kind,
               "seed": seed, "status": job.output.get(f"{key}:state", "QUEUED"),
               "error": job.output.get(f"{key}:error"), "test_error": job.output.get(f"{key}:test_error"),
               "run_id": job.output.get(f"{key}:run"), "evaluation_id": job.output.get(f"{key}:evaluation"),
               "final_test_id": job.output.get(f"{key}:final")}
        if row["run_id"]:
            run, ev, final = _resolve_cell(root, job, key)
            row.update(validation_metrics=(ev.metrics if ev else None), test_metrics=(final.metrics if final else None),
                       runtime_seconds=run.runtime_seconds, model_artifact_sha256=run.model_artifact_sha256)
        cells.append(row)
    families = []
    for index, variant in enumerate(_plan(job).variants):
        for role, field in (("VALIDATION", "validation_metrics"), ("TEST", "test_metrics")):
            included = [c[field] for c in cells if c["variant_index"] == index and c.get(field)]
            if not included:
                continue
            families.append({"name": variant.name, "role": role, "count": len(included), "planned": len(variant.seeds),
                "complete": len(included) == len(variant.seeds),
                "mean": {m: mean(v[m] for v in included) for m in _metrics(job.request["dataset"]["task"])},
                "sd": {m: stdev(v[m] for v in included) if len(included) > 1 else None for m in _metrics(job.request["dataset"]["task"])}})
    projected = job.model_dump(mode="json")
    if test_state:
        projected["output"]["final_test_state"] = test_state
    # A successful fit loop does not imply every expected result was persisted.
    validation_result_status = job.status.value.upper()
    if job.status == JobStatus.SUCCEEDED and (
        any(c["status"] != "SUCCEEDED" or not c["evaluation_id"] for c in cells)
        or any(k == "comparison_error" or k.startswith("study_error:") for k in job.output)
        or (len(cells) >= 2 and not job.output.get("comparison_id"))
        or any(len(v.seeds) >= 3 and not job.output.get(f"study:{i}") for i, v in enumerate(_plan(job).variants))
    ):
        validation_result_status = "PARTIAL"
    return {"job": projected, "cells": cells, "families": families, "active": active,
            "validation_result_status": validation_result_status,
            "interrupted": (job.status == JobStatus.RUNNING and not active) or test_interrupted}


def saved_deep_inspection(root, job, key, run, evaluation):
    sha = job.output.get(f"deep_trace:{key}")
    if not sha:
        return None
    from ruflex.application.deep_inspection import verify_saved_trace
    with ArtifactStore(root).open(ArtifactRef(sha256=sha)) as handle:
        trace = json.load(handle)
    verify_saved_trace(trace, run, evaluation)
    return trace


def deep_inspection(root: Path, job_id: UUID, key: str, source_row: int, *, save: bool = False):
    from ruflex.application.deep_inspection import inspect_run
    with _lock:
        job = _load(root, job_id)
        _binding(root, job)
        _, backend = resolve_execution_backend(job.execution_backend_key)
        if save and backend.is_active(project_root=root, job_id=job_id):
            raise ValueError("Wait for the active operation before saving native inspection.")
        run, evaluation, _ = _resolve_cell(root, job, key)
        trace = inspect_run(root, run, evaluation, source_row)
        if save:
            ref = ArtifactStore(root).ingest_bytes(_json(trace).encode("utf-8"), metadata=ArtifactMetadata(
                media_type="application/vnd.ruflex.native-deep-trace+json", source_kind="generated",
                original_name=f"deep-trace-{run.run_id}-{source_row}.json",
                parent_artifacts=[run.model_artifact_sha256, run.preprocessing_artifact_sha256],
                producer={"service": "research_studio", "run_id": str(run.run_id)}))
            job.output[f"deep_trace:{key}"] = ref.sha256
            _save(root, job)
        return trace


def cell_detail(root: Path, job_id: UUID, key: str):
    with _lock:
        job = _load(root, job_id)
    _binding(root, job)
    _, backend = resolve_execution_backend(job.execution_backend_key)
    test_access_state(root, job, active=backend.is_active(project_root=root, job_id=job_id))
    run, evaluation, final = _resolve_cell(root, job, key)
    frame = load_dataset_frame(root)
    vg, vr = _group_metrics(frame, job.request.get("group_column"), run.prediction_preview) if run.task == "regression" else ([], None)
    tg, te = _group_metrics(frame, job.request.get("group_column"), final.prediction_rows if final else []) if run.task == "regression" else ([], None)
    return {"run": run.model_dump(mode="json"), "validation": evaluation.model_dump(mode="json") if evaluation else None,
            "test": final.model_dump(mode="json") if final else None, "validation_groups": vg,
            "validation_equal_group_rmse": vr, "test_groups": tg, "test_equal_group_rmse": te,
            "deep_inspection": saved_deep_inspection(root, job, key, run, evaluation)}


def _final_test(root, job, evaluations):
    try:
        marker = json.loads(tr._research_access_path(root, job.request["dataset"]["dataset_fingerprint"]).read_text(encoding="utf-8"))
        for key, evaluation_id in evaluations:
            try:
                threshold = marker.get("threshold_ids", {}).get(evaluation_id)
                result = tr.evaluate_final_test(root, UUID(evaluation_id), research_experiment_id=str(job.job_id), threshold_id=UUID(threshold) if threshold else None)
                job.output[f"{key}:final"] = str(result.final_test_id)
            except Exception as error:
                job.output[f"{key}:test_error"] = str(error)
            _save(root, job)
        job.output["final_test_state"] = "USED" if all(f"{key}:final" in job.output for key, _ in evaluations) else "USED_PARTIAL"
    except Exception as error:
        job.output["final_test_state"] = "USED_PARTIAL"
        job.output["final_test_error"] = str(error)
    finally:
        _save(root, job)


def open_final_test(root: Path, job_id: UUID, confirmed: bool):
    if not confirmed:
        raise ValueError("Explicit confirmation is required to open TEST for the frozen matrix.")
    with _lock:
        job = _load(root, job_id)
        contract, split = _binding(root, job)
        if job.status not in {JobStatus.SUCCEEDED, JobStatus.FAILED} or not job.finished_at or job.output.get("final_test_state"):
            raise ValueError("The experiment must finish first; TEST may only be opened once.")
        tr._ensure_validation_policy_selection_open(root)
        evaluations = []
        for key, *_ in _cells(job):
            if job.output.get(f"{key}:state") == "SUCCEEDED":
                run, evaluation, _ = _resolve_cell(root, job, key)
                if not evaluation or not tr.verify_training_model_artifact(root, run):
                    raise ValueError("Frozen validation/model evidence is unavailable.")
                evaluations.append((key, str(evaluation.evaluation_id)))
        if not evaluations:
            raise ValueError("No saved validation evaluations to open TEST for.")
        if len({value for _, value in evaluations}) != len(evaluations):
            raise ValueError("Frozen TEST matrix contains duplicate evaluation identities.")
        _, backend = resolve_execution_backend(job.execution_backend_key)
        if backend.is_active(project_root=root, job_id=job_id) or any(other.status == JobStatus.RUNNING and backend.is_active(project_root=root, job_id=other.job_id) for other in list_jobs(root, kind=KIND)):
            raise ValueError("Training is still active; wait until it finishes.")
        # Freeze the entire list before the first prediction, even when the first
        # evaluation fails after access. Existing FINAL-TEST remains authoritative.
        # Binary Flat uses the existing validation-only F1 policy, frozen per
        # cell before TEST. Regression keeps its original unthresholded marker.
        thresholds = None
        if contract.task == "binary_classification":
            thresholds = {value: str(tr.select_validation_threshold(root, UUID(value), objective="f1").threshold_id)
                          for _, value in evaluations}
        tr.record_research_test_access(root, contract.dataset_fingerprint, [value for _, value in evaluations], str(job_id), threshold_ids=thresholds)
        job.output["final_test_state"] = "RUNNING"
        job.output["final_test_count"] = str(len(evaluations))
        persist_job(root, job)
        if not backend.submit(project_root=root, job_id=job_id, operation=lambda: _final_test(root, job, evaluations)):
            raise ValueError("TEST access is recorded; execution could not start. No automatic retry.")
        return job.model_copy(deep=True)


def fnf_structure(root: Path, job_id: UUID, key: str):
    """Inspect the *trained* bundle and validation activation, never initial spec alone."""
    with _lock:
        job = _load(root, job_id)
    _binding(root, job)
    run, evaluation, _ = _resolve_cell(root, job, key)
    if run.model_kind != "flat_neuro_fuzzy" or run.adapter_key != "native_flat_neuro_fuzzy" or not evaluation:
        raise ValueError("Select a saved native FNF validation run.")
    return flat_run_structure(root, run)


def flat_run_structure(root: Path, run):
    """Read-only trained native Flat inspection on frozen VALIDATION rows."""
    import torch
    from ruflex.application.model_runtime import frozen_validation_inputs
    from ruanfis.serialization import serialize_model_config
    from ruflex.runtime.compatibility import resolve_run_adapter
    from ruflex.models.flat_nf.membership import load_product_flat_model, validate_run_membership
    if run.model_kind != "flat_neuro_fuzzy" or resolve_run_adapter(run).descriptor.identity.key != "native_flat_neuro_fuzzy":
        raise ValueError("Select a saved native FNF validation run.")
    validation_rows, validation_features = frozen_validation_inputs(root, run)
    validate_run_membership(run)
    with ArtifactStore(root).open(ArtifactRef(sha256=run.model_artifact_sha256)) as source, tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "model.pt"
        path.write_bytes(source.read())
        model = load_product_flat_model(path, run.model_spec, preprocessing_identity=run.preprocessing_artifact_sha256, task=run.task, feature_names=run.feature_columns)
    backend = model.backend_model
    backend.eval()
    layers = []
    with torch.no_grad():
        _, trace = model.trace(validation_features)
        blocks = [(connected.block, block_trace, True)
                  for stage, stage_trace in zip(backend.stages, trace.stage_traces, strict=True)
                  for connected, block_trace in zip(stage.blocks, stage_trace.block_traces, strict=True)]
        blocks.append((backend.decision_layer, trace.decision_trace, False))
        for layer, evidence, is_feature in blocks:
            normalized = evidence.normalized_rule_weights.detach().cpu().numpy()
            raw = evidence.raw_rule_weights.detach().cpu().numpy()
            gates = layer.rule_probabilities.detach().cpu().tolist()
            winners = normalized.argmax(axis=1)
            variables = []
            for variable in layer.variables:
                mf = variable.membership
                variables.append({"name": variable.name, "terms": list(variable.term_names),
                                  "kind": type(mf).__name__,
                                  **{name: getattr(mf, name).detach().cpu().tolist() for name in ("centers", "spreads", "widths", "slopes", "working_range") if hasattr(mf, name)}})
            rules = []
            for i, rule in enumerate(layer.rule_base.rules):
                antecedents = [{"variable": layer.variables[a.variable_index].name, "term": layer.variables[a.variable_index].term_names[a.term_index]} for a in rule.antecedents]
                consequent = ({"values": layer.consequents[i].detach().cpu().tolist()} if is_feature else
                              {"bias": layer.rule_bias[i].detach().cpu().tolist(), "weights": layer.rule_weights[i].detach().cpu().tolist()})
                rules.append({"index": i, "name": layer.rule_base.names[i], "antecedents": antecedents,
                              "gate_probability": gates[i], "consequent": consequent,
                              "mean_normalized_weight": float(normalized[:, i].mean()),
                              "mean_raw_weight": float(raw[:, i].mean()), "max_normalized_weight": float(normalized[:, i].max()),
                              "dominant_count": int((winners == i).sum()), "low_activity": bool(normalized[:, i].mean() < .01)})
            covered = sorted({a["variable"] for rule in rules for a in rule["antecedents"]})
            layers.append({"name": layer.name, "role": "feature" if is_feature else "decision", "variables": variables,
                           "covered": covered, "missing": [v["name"] for v in variables if v["name"] not in covered],
                           "rules": rules, "rule_count": len(rules), "output_names": list(layer.output_names)})
    return {"run_id": str(run.run_id), "model_artifact_sha256": run.model_artifact_sha256, "role": "VALIDATION",
            "row_count": len(validation_rows), "rule_generation_mode": run.model_spec["feature_block"].get("rule_generation_mode", "prototype"),
            "layers": layers, "trained_config": serialize_model_config(backend),
            **({"membership_kind": "sigmoid", "sigmoid_diagnostics": run.training_summary.get("sigmoid_diagnostics")} if run.model_spec.get("membership_kind") == "sigmoid" else {}),
            "scientific_note": "Antecedent coverage is structural, not a proof of predictive influence. Activity is descriptive on frozen VALIDATION rows; low activity means mean normalized weight < 0.01."}


def explain_cell(root: Path, job_id: UUID, key: str, source_row: int, method: str):
    from ruflex.application.capabilities import negotiate_run_capabilities
    from ruflex.application.evidence import create_runtime_explanation, check_explanation
    with _lock:
        job = _load(root, job_id)
        _binding(root, job)
        _, backend = resolve_execution_backend(job.execution_backend_key)
        if backend.is_active(project_root=root, job_id=job_id):
            raise ValueError("Wait for the experiment operation to finish before generating evidence.")
        run, evaluation, _ = _resolve_cell(root, job, key)
        if not evaluation or source_row not in {row.source_row for row in evaluation.prediction_preview}:
            raise ValueError("Choose a frozen VALIDATION observation; TEST is not used for explanation selection.")
        available = {d.capability for d in negotiate_run_capabilities(run).decisions if d.status == "AVAILABLE"}
        if method not in available or method not in {"occlusion", "shap", "tree_shap", "integrated_gradients", "gradient_shap"}:
            raise ValueError("The selected post-hoc method is not supported by this run.")
        frame = load_dataset_frame(root)
        try:
            sample = {name: float(frame.loc[source_row, name]) for name in run.feature_columns}
        except (ValueError, TypeError) as error:
            raise ValueError("This explanation route requires numeric raw input values.") from error
        if not all(math.isfinite(v) for v in sample.values()):
            raise ValueError("Choose a validation observation with finite numeric input values.")
        explanation = create_runtime_explanation(root, explainer_key=method, run_id=run.run_id, sample=sample)
        # Synchronous existing route avoids the unresolved Windows evidence-job path.
        prefix = f"explanation:{explanation.explanation_id}"
        job.output[prefix] = key
        job.output[f"source:{explanation.explanation_id}"] = str(source_row)
        _save(root, job)
        check = None
        error = None
        try:
            check = check_explanation(root, explanation.explanation_id)
            job.output[f"check:{explanation.explanation_id}"] = str(check.check_id)
        except Exception as exc:
            error = str(exc)
            job.output[f"check_error:{explanation.explanation_id}"] = error
        _save(root, job)
    return {"explanation": explanation.model_dump(mode="json"), "check": check.model_dump(mode="json") if check else None, "check_error": error, "source_row": source_row}


def saved_explanations(root: Path, job_id: UUID, key: str):
    from ruflex.application.evidence import load_explanation, load_explanation_check
    with _lock:
        job = _load(root, job_id)
    run, _, _ = _resolve_cell(root, job, key)
    items = []
    for name, value in job.output.items():
        if not name.startswith("explanation:") or value != key:
            continue
        eid = name.split(":", 1)[1]
        explanation = load_explanation(root, UUID(eid))
        if explanation.run_id != run.run_id or explanation.model_artifact_sha256 != run.model_artifact_sha256:
            raise ValueError("Saved explanation is not bound to this run.")
        check = load_explanation_check(root, UUID(job.output[f"check:{eid}"])) if f"check:{eid}" in job.output else None
        items.append({"explanation": explanation.model_dump(mode="json"), "check": check.model_dump(mode="json") if check else None,
                      "check_error": job.output.get(f"check_error:{eid}"), "source_row": int(job.output[f"source:{eid}"])})
    return items


def _csv(rows):
    if not rows:
        return ""
    result = StringIO(newline="")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(result, fieldnames=columns)
    writer.writeheader(); writer.writerows(rows)
    return result.getvalue()


def _json(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)


def _plots(rows, trajectory, role):
    from matplotlib.figure import Figure
    target = np.asarray([row.target for row in rows])
    prediction = np.asarray([row.prediction for row in rows])
    fig = Figure(figsize=(9, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    low, high = float(min(target.min(), prediction.min())), float(max(target.max(), prediction.max()))
    left.scatter(target, prediction, s=12); left.plot([low, high], [low, high], linestyle="--")
    left.set(xlabel="Actual", ylabel="Prediction", title=f"{role}: actual vs predicted")
    right.scatter(prediction, target - prediction, s=12); right.axhline(0, linestyle="--")
    right.set(xlabel="Prediction", ylabel="Actual - prediction", title=f"{role}: residuals")
    output = BytesIO(); fig.savefig(output, format="svg")
    result = {f"{role.lower()}-predictions.svg": output.getvalue()}
    if trajectory and role == "VALIDATION":
        fig = Figure(figsize=(7, 4), layout="constrained"); ax = fig.subplots()
        ax.plot([p.epoch for p in trajectory], [p.train_loss for p in trajectory], label="TRAIN")
        valid = [p for p in trajectory if p.validation_loss is not None]
        if valid:
            ax.plot([p.epoch for p in valid], [p.validation_loss for p in valid], label="VALIDATION")
        ax.set(xlabel="Epoch", ylabel="Loss", title="Training trajectory"); ax.legend()
        out = BytesIO(); fig.savefig(out, format="svg"); result["learning.svg"] = out.getvalue()
    return result


def export_experiment(root: Path, job_id: UUID):
    """One scientific ZIP, reusing verified ArtifactStore bytes and native evidence."""
    with _lock:
        job = _load(root, job_id)
        contract, split = _binding(root, job)
        view = experiment_view(root, job_id)
        if view["active"]:
            raise ValueError("Finish the active operation before exporting a consistent snapshot.")
        # The verified view may include canonically saved final objects whose
        # receipt was interrupted. Include them in the report without re-fit.
        test_access_state(root, job, active=False)
        frame = load_dataset_frame(root)
        store = ArtifactStore(root)
        entries = {"experiment.json": _json(view), "dataset-contract.json": contract.model_dump_json(indent=2),
                   "split-contract.json": split.model_dump_json(indent=2)}
        metric_rows, group_rows, prediction_rows, artifacts = [], [], [], {contract.source_artifact_sha256}
        for key, index, variant, seed in _cells(job):
            if f"{key}:run" not in job.output:
                continue
            run, ev, final = _resolve_cell(root, job, key)
            prefix = f"runs/{index}-{seed}/"
            entries[prefix + "training-run.json"] = run.model_dump_json(indent=2)
            if ev:
                entries[prefix + "validation-evaluation.json"] = ev.model_dump_json(indent=2)
            if final:
                entries[prefix + "final-test.json"] = final.model_dump_json(indent=2)
            for role, rows, metrics in [("VALIDATION", run.prediction_preview, run.validation_metrics), ("TEST", final.prediction_rows if final else [], final.metrics if final else {})]:
                if not rows:
                    continue
                groups, equal_rmse = _group_metrics(frame, split.group_column, rows) if run.task == "regression" else ([], None)
                base = {"variant": variant.name, "model_kind": run.model_kind, "seed": seed, "role": role, "run_id": str(run.run_id)}
                metric_rows.append({**base, **metrics, "equal_group_rmse": equal_rmse, "runtime_seconds": run.runtime_seconds})
                group_rows.extend({**base, **g} for g in groups)
                prediction_rows.extend({**base, "source_row": r.source_row, "row_identity": r.row_identity, "actual": r.target, "prediction": r.prediction, **({"residual": r.target-r.prediction} if run.task == "regression" else {"probability": r.probability, "predicted_label": r.predicted_label})} for r in rows)
                if run.task == "regression":
                    entries.update({prefix + name: content for name, content in _plots(rows, run.trajectory, role).items()})
            if final and final.threshold_id:
                entries[prefix + "decision-threshold.json"] = tr.load_decision_threshold(root, final.threshold_id).model_dump_json(indent=2)
            if run.model_kind == "flat_neuro_fuzzy" and ev:
                try:
                    entries[prefix + "fnf-structure.json"] = _json(fnf_structure(root, job_id, key))
                except Exception as error:
                    entries[prefix + "fnf-structure-error.txt"] = str(error)
            if run.model_kind == "deep_fuzzy_feature_learning":
                trace = saved_deep_inspection(root, job, key, run, ev)
                entries[prefix + "deep-inspection-status.json"] = _json({"saved": trace is not None, "run_id": str(run.run_id), "role": "VALIDATION"})
                if trace is not None:
                    entries[prefix + "deep-inspection.json"] = _json(trace)
                    artifacts.add(job.output[f"deep_trace:{key}"])
            entries[prefix + "explanations.json"] = _json(saved_explanations(root, job_id, key))
            for sha in (run.model_artifact_sha256, run.preprocessing_artifact_sha256):
                if sha:
                    artifacts.add(sha)
        access_path = tr._research_access_path(root, contract.dataset_fingerprint)
        if view["job"]["output"].get("final_test_state") and access_path.is_file():
            entries["final-test-access.json"] = access_path.read_bytes()
        entries["metrics.csv"] = _csv(metric_rows); entries["group-metrics.csv"] = _csv(group_rows); entries["predictions.csv"] = _csv(prediction_rows)
        families = [{"variant": f["name"], "role": f["role"], "count": f["count"], "planned": f["planned"], "complete": f["complete"], **{f"{m}_mean": f["mean"][m] for m in _metrics(job.request["dataset"]["task"])}, **{f"{m}_sd": f["sd"][m] for m in _metrics(job.request["dataset"]["task"])}} for f in view["families"]]
        entries["families.csv"] = _csv(families)
        for sha in sorted(artifacts):
            with store.open(ArtifactRef(sha256=sha)) as handle:
                entries[f"artifacts/{sha}"] = handle.read()
        if job.output.get("comparison_id"):
            entries["analysis-comparison.json"] = tr.load_validation_comparison(root, UUID(job.output["comparison_id"])).model_dump_json(indent=2)
        for index, variant in enumerate(_plan(job).variants):
            sid = job.output.get(f"study:{index}")
            if sid:
                entries[f"studies/{index}.json"] = tr.load_training_study(root, UUID(sid)).model_dump_json(indent=2)
        report = ["# RuFLEX Research Studio", "", f"Experiment: {_plan(job).name}", f"Dataset: `{contract.dataset_fingerprint}`; target: {contract.target}", f"Split: `{split.split_identity}` ({split.family})", f"Rows: {job.request['split_counts']}", f"Training: {job.status.value}; validation results: {view['validation_result_status']}; TEST: {view['job']['output'].get('final_test_state', 'LOCKED')}", "", "All planned seeds are retained. Incomplete families are descriptive only. No test-based selection.", "", "| Variant | Seed | Role | MAE | MSE | RMSE | R2 | Equal-group RMSE |", "|---|---:|---|---:|---:|---:|---:|---:|"]
        if contract.task == "binary_classification":
            report[-2:] = ["| Variant | Seed | Role | Accuracy | Precision | Recall | F1 |", "|---|---:|---|---:|---:|---:|---:|"]
            report.insert(-2, "VALIDATION uses the saved model's default threshold 0.5; TEST uses a per-cell raw F1 threshold frozen from VALIDATION before access. Regression group RMSE and residual plots do not apply.")
        for row in metric_rows:
            if contract.task == "binary_classification":
                report.append(f"| {row['variant'].replace('|', '/')} | {row['seed']} | {row['role']} | " + " | ".join(f"{row[m]:.6g}" for m in BINARY_METRICS) + " |")
                continue
            report.append(f"| {row['variant'].replace('|', '/')} | {row['seed']} | {row['role']} | {row['mae']:.6g} | {row['mse']:.6g} | {row['rmse']:.6g} | {row['r2']:.6g} | {row['equal_group_rmse'] if row['equal_group_rmse'] is not None else 'N/A'} |")
        report.extend(["", "## Execution outcomes", *[f"- {cell['name']} / {cell['seed']}: {cell['status']}; {cell.get('error') or cell.get('test_error') or ''}" for cell in view["cells"]], "", "Structural rule coverage does not demonstrate feature influence. Activity is validation-only. Native forward traces are distinct from post-hoc explanations; neither establishes causality. Artifact names are their SHA-256 identities. The ZIP includes the original raw dataset artifact (including held-out rows); handle as sensitive and do not use TEST for selection. This report is not a portable project."])
        entries["REPORT.md"] = "\n".join(report) + "\n"
        import hashlib
        payloads = {name: value.encode("utf-8") if isinstance(value, str) else value for name, value in entries.items()}
        payloads["SHA256SUMS.txt"] = "".join(f"{hashlib.sha256(value).hexdigest()}  {name}\n" for name, value in sorted(payloads.items())).encode()
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, content in payloads.items():
                archive.writestr(name, content)
        payload = buffer.getvalue()
        ref = store.ingest_bytes(payload, metadata=ArtifactMetadata(media_type="application/zip", source_kind="generated", original_name=f"research-{job_id}.zip", parent_artifacts=sorted(artifacts), producer={"service": "research_studio"}))
        job.output["latest_export_sha256"] = ref.sha256
        _save(root, job)
    return payload, ref.sha256
