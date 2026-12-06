"""External batch inference, deliberately separate from validation/final TEST.

Only a project-owned TrainingRun and its frozen artifacts may be replayed.
The caller supplies a new tabular file, not a model, split, or policy.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

from ruflex.application.artifacts import ArtifactIntegrityError, ArtifactMetadata, ArtifactRef, ArtifactStore
from ruflex.application.datasets import (DatasetContract, SplitContract, _fitted_transform_steps, _rows_hash, _split_identity,
                                         _validate_role_rows, load_frozen_transform_pipeline_contract, row_identity)
from ruflex.application.model_runtime import _apply_frozen_preprocessing, predict_persisted_run, probability_prediction
from ruflex.domain.training import TrainingRun
from ruflex.runtime.compatibility import resolve_run_adapter
from ruflex.runtime.errors import RuntimeIncompatibleError

MEDIA_TYPE = "application/vnd.ruflex.external-prediction+json"
MAX_ROWS = 10_000
NOTE = ("External predictions on user-supplied data; not validation, final TEST, or proof of external validity. "
        "The original TEST partition is not opened. Independence of uploaded rows is declared by the user, not verified. "
        "Binary predictions use the model's native 0.5 threshold, not a selected/calibrated validation policy.")


class ExternalPredictionRow(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    row: int = Field(ge=1)
    prediction: float
    probability: float | None = None
    truth: float | None = None


class ExternalPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1] = 1
    purpose: Literal["EXTERNAL_PREDICTION"] = "EXTERNAL_PREDICTION"
    prediction_id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    run_id: UUID
    model_kind: str
    task: Literal["regression", "binary_classification"]
    adapter_identity: str
    model_artifact_sha256: str
    preprocessing_artifact_sha256: str
    transform_pipeline_id: str
    pipeline_identity: str
    training_dataset_fingerprint: str
    input_sha256: str
    input_filename: str
    input_format: Literal["csv", "xlsx"]
    feature_order: list[str]
    target: str
    has_target: bool
    labelled_count: int
    row_count: int
    missing_feature_counts: dict[str, int]
    unknown_category_counts: dict[str, int]
    metrics: dict[str, float]
    rows: list[ExternalPredictionRow]
    scientific_note: str = NOTE

    @model_validator(mode="after")
    def validate_rows(self):
        if (not 0 < self.row_count <= MAX_ROWS or len(self.rows) != self.row_count
            or [r.row for r in self.rows] != list(range(1, self.row_count + 1))
            or sum(r.truth is not None for r in self.rows) != self.labelled_count
            or (not self.has_target and self.labelled_count) or (not self.labelled_count and self.metrics)):
            raise ValueError("External result row or target provenance is inconsistent.")
        return self


class ExternalPredictionReceipt(BaseModel):
    artifact_sha256: str
    result: ExternalPrediction


class ExternalPredictionSummary(BaseModel):
    artifact_sha256: str
    prediction_id: UUID
    created_at: datetime
    run_id: UUID
    model_kind: str
    input_filename: str
    row_count: int


def _frozen_preprocessor(root: Path, run: TrainingRun) -> tuple[dict, str]:
    """Validate saved bindings without loading the original dataset or TEST."""
    if not all((run.dataset_fingerprint, run.dataset_artifact_sha256, run.preprocessing_artifact_sha256,
                run.transform_pipeline_id, run.split.split_identity)):
        raise RuntimeIncompatibleError("This saved run lacks frozen preprocessing provenance. Choose a compatible run.")
    store = ArtifactStore(root)
    ref = ArtifactRef(sha256=run.preprocessing_artifact_sha256)
    with store.open(ref) as handle:
        fitted = json.load(handle)
    model_ref = ArtifactRef(sha256=run.model_artifact_sha256)
    check = store.verify(model_ref)
    if not check.valid:
        raise RuntimeIncompatibleError(check.message)
    model_record = store._read_matching_record(model_ref, store._blob(model_ref.sha256).stat().st_size)
    if not {run.dataset_artifact_sha256, ref.sha256} <= set(model_record.parent_artifacts):
        raise RuntimeIncompatibleError("Saved preprocessing is not bound to the model artifact.")
    pipeline = load_frozen_transform_pipeline_contract(root, UUID(run.transform_pipeline_id), dataset_fingerprint=run.dataset_fingerprint)
    encoding = fitted.get("categorical_encoding", {})
    categorical = encoding.get("columns", [])
    fit_ids = fitted.get("fit_case_identities", [])
    if (fitted.get("format") != "ruflex.preprocessing/v2" or fitted.get("fit_scope") != "train_only"
        or fitted.get("dataset_fingerprint") != run.dataset_fingerprint
        or fitted.get("dataset_artifact_sha256") != run.dataset_artifact_sha256
        or fitted.get("feature_columns") != run.feature_columns
        or fitted.get("input_schema", {}).get("feature_columns") != run.feature_columns
        or fitted.get("output_schema", {}).get("feature_columns") != run.feature_columns
        or fitted.get("normalization") != run.normalization
        or run.normalization.get("feature_columns") != run.feature_columns
        or fitted.get("missing_value_policy") != "train_median_or_mode"
        or set(fitted.get("imputation_values", {})) != set(run.feature_columns)
        or encoding.get("kind") != "ordinal" or encoding.get("unknown_value") != -1.0
        or len(set(categorical)) != len(categorical) or not set(categorical) <= set(run.feature_columns)
        or set(encoding.get("categories", {})) != set(categorical)
        or not isinstance(fit_ids, list) or len(set(fit_ids)) != run.split.train_count or len(fit_ids) != run.split.train_count
        or not fit_ids or pipeline.feature_order != run.feature_columns
        or pipeline.split_contract_id != run.split.split_contract_id
        or pipeline.preprocessing_artifact_sha256 != ref.sha256
        or pipeline.steps != _fitted_transform_steps(run.feature_columns, fitted["imputation_values"], categorical,
                                                   encoding["categories"], run.normalization, ref.sha256)):
        raise RuntimeIncompatibleError("Frozen preprocessing schema or binding is incompatible with the saved model.")
    # Membership metadata is sufficient. Never read original feature/target values,
    # even to verify their hash. Historical runs without SplitContract must carry
    # the immutable fit identities and disjoint saved validation identities.
    validation_ids = {r.row_identity for r in run.prediction_preview}
    if (len(validation_ids) != run.split.validation_count or None in validation_ids
        or any(r.source_row is None or r.row_identity != row_identity(run.dataset_fingerprint, r.source_row)
               for r in run.prediction_preview) or set(fit_ids) & validation_ids):
        raise RuntimeIncompatibleError("Saved fit and validation identities are incompatible.")
    if run.split.split_contract_id:
        split_id = UUID(run.split.split_contract_id)
        split = SplitContract.model_validate_json((root / "data" / "splits" / f"{split_id}.json").read_text(encoding="utf-8"))
        roles = split.role_source_rows
        _validate_role_rows(roles)
        identity_column = {"GROUP": split.group_column, "TEMPORAL": split.time_column,
            "SITE_HOLDOUT": split.site_column, "DEVICE_HOLDOUT": split.device_column,
            "SPATIAL": split.spatial_column, "REGIME": split.regime_column}.get(split.family)
        contract = DatasetContract(dataset_fingerprint=run.dataset_fingerprint, source_artifact_sha256=run.dataset_artifact_sha256,
            target=run.target, task=run.task, feature_columns=run.feature_columns)
        if (split.split_id != split_id or split.dataset_fingerprint != run.dataset_fingerprint
            or split.dataset_artifact_sha256 != run.dataset_artifact_sha256 or split.split_identity != run.split.split_identity
            or split.family.lower() != run.split.family or split.split_seed != run.split.split_seed
            or split.validation_fraction != run.split.validation_fraction or split.test_fraction != run.split.test_fraction
            or split.split_identity != _split_identity(contract, family=split.family, split_seed=split.split_seed, identity_column=identity_column, role_rows=roles)
            or split.role_identity_hashes != run.split.role_identity_hashes
            or any(split.role_identity_hashes[r] != _rows_hash(run.dataset_fingerprint, roles[r]) for r in ("train", "validation", "test"))
            or [len(roles[r]) for r in ("train", "validation", "test")] != [run.split.train_count, run.split.validation_count, run.split.test_count]
            or set(fit_ids) != {row_identity(run.dataset_fingerprint, i) for i in roles["train"]}
            or validation_ids != {row_identity(run.dataset_fingerprint, i) for i in roles["validation"]}):
            raise RuntimeIncompatibleError("Saved SplitContract membership is incompatible with frozen TRAIN preprocessing.")
    elif run.split.family != "random_holdout" or run.split.role_identity_hashes:
        raise RuntimeIncompatibleError("Missing declared SplitContract for this run.")
    return fitted, pipeline.pipeline_identity


def _read_frame(raw: bytes, fmt: str, run: TrainingRun, categorical: list[str]) -> pd.DataFrame:
    if fmt == "csv":
        # pandas mangles duplicate names and may infer an index from ragged CSV.
        # Check the literal header and row widths first; keep category lexemes.
        reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        count = 0
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError("CSV row width does not match its header.")
            count += 1
            if count > MAX_ROWS:
                raise ValueError(f"External input is limited to {MAX_ROWS} rows.")
        frame = pd.read_csv(BytesIO(raw), dtype={c: "string" for c in categorical}, nrows=MAX_ROWS + 1)
    elif fmt == "xlsx":
        header = pd.read_excel(BytesIO(raw), header=None, nrows=1, dtype=object, keep_default_na=False).iloc[0].tolist()
        frame = pd.read_excel(BytesIO(raw), dtype=object, nrows=MAX_ROWS + 1)
    else:
        raise ValueError("External input must be CSV or XLSX.")
    if not header or any(not isinstance(c, str) or not c.strip() for c in header) or len(set(header)) != len(header):
        raise ValueError("Input headers must be nonempty, unique text names.")
    if list(frame.columns) != header:
        raise ValueError("Parsed input columns do not match literal headers.")
    expected = set(run.feature_columns)
    actual = set(header) - {run.target}
    if actual != expected:
        raise ValueError(f"Feature composition mismatch: missing {sorted(expected-actual)}; unexpected {sorted(actual-expected)}.")
    if [c for c in header if c != run.target] != run.feature_columns:
        raise ValueError(f"Feature order mismatch. Required: {run.feature_columns}.")
    if not 0 < len(frame) <= MAX_ROWS:
        raise ValueError(f"External input must contain 1 to {MAX_ROWS} rows.")
    return frame.reset_index(drop=True)


def _numeric(values: pd.Series, name: str, *, fmt: str) -> pd.Series:
    observed = values.dropna()
    if any(isinstance(v, (bool, np.bool_)) for v in observed):
        raise ValueError(f"Column {name!r} requires numeric values, not booleans.")
    if fmt == "xlsx" and any(not isinstance(v, (int, float, np.integer, np.floating)) for v in observed):
        raise ValueError(f"Column {name!r} requires numeric Excel cells.")
    try:
        numeric = pd.to_numeric(values, errors="raise").astype(float)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Column {name!r} contains non-numeric values.") from error
    if not np.isfinite(numeric.dropna().to_numpy()).all():
        raise ValueError(f"Column {name!r} contains non-finite values.")
    return numeric


def _metrics(task: str, truth: np.ndarray, pred: np.ndarray, probability: np.ndarray | None) -> dict[str, float]:
    known = np.isfinite(truth)
    if not known.any():
        return {}
    y, p = truth[known], pred[known]
    if task == "regression":
        err = p-y
        mse = float(np.mean(err**2))
        result = {"mae": float(np.mean(np.abs(err))), "mse": mse, "rmse": math.sqrt(mse)}
        if len(y) >= 2 and np.var(y) > 0:
            result["r2"] = float(1-mse/np.var(y))
    else:
        prob = probability[known]
        result = {"accuracy": float(accuracy_score(y, p)), "precision": float(precision_score(y, p, zero_division=0)),
                  "recall": float(recall_score(y, p, zero_division=0)), "f1": float(f1_score(y, p, zero_division=0)),
                  "brier": float(np.mean((prob-y)**2))}
        if len(np.unique(y)) == 2:
            result.update(roc_auc=float(roc_auc_score(y, prob)), pr_auc=float(average_precision_score(y, prob)))
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("External metrics are non-finite; check the scale of target values.")
    return result


def run_external_prediction(root: Path, *, run_id: UUID, raw: bytes, filename: str,
                            source_format: Literal["csv", "xlsx"], media_type: str) -> ExternalPredictionReceipt:
    from ruflex.application.training import load_training_run, list_training_runs

    run = load_training_run(root, run_id)
    if run.run_id != run_id:
        raise RuntimeIncompatibleError("Training run identity mismatch.")
    input_hash = hashlib.sha256(raw).hexdigest()
    # Refuse the known original datasets by identity without reading their rows.
    if input_hash in {r.dataset_artifact_sha256 for r in list_training_runs(root)}:
        raise ValueError("A known training dataset cannot be submitted as external data. Use the dedicated scientific evaluation route.")
    adapter = resolve_run_adapter(run)
    fitted, pipeline_identity = _frozen_preprocessor(root, run)
    encoding = fitted["categorical_encoding"]
    categorical = encoding["columns"]
    frame = _read_frame(raw, source_format, run, categorical)
    has_target = run.target in frame
    truth = _numeric(frame[run.target], run.target, fmt=source_format).to_numpy() if has_target else np.full(len(frame), np.nan)
    if run.task == "binary_classification" and not np.isin(truth[np.isfinite(truth)], [0.0, 1.0]).all():
        raise ValueError("Binary target must contain only 0 and 1 (or missing labels).")
    missing = {c: int(frame[c].isna().sum()) for c in run.feature_columns}
    unknown = {}
    for c in run.feature_columns:
        if c in categorical:
            observed = frame[c].dropna()
            if any(not isinstance(v, str) for v in observed):
                raise ValueError(f"Column {c!r} requires categorical text values.")
            unknown[c] = int((~observed.isin(encoding["categories"][c])).sum())
            # Convert to object to allow filling a saved categorical mode.
            frame[c] = frame[c].astype(object)
        else:
            frame[c] = _numeric(frame[c], c, fmt=source_format)
    matrix = _apply_frozen_preprocessing(frame, run, list(frame.index), fitted)
    replay = predict_persisted_run(root, run, matrix)
    prediction = np.asarray(replay.prediction, dtype=float).reshape(-1)
    probability = probability_prediction(replay, task=run.task) if run.task == "binary_classification" else None
    if probability is not None and not np.array_equal(prediction, (probability >= .5).astype(float)):
        raise RuntimeIncompatibleError("Adapter returned incompatible native binary class semantics.")
    metrics = _metrics(run.task, truth, prediction, probability)
    rows = [ExternalPredictionRow(row=i+1, prediction=float(p), probability=None if probability is None else float(probability[i]),
                                  truth=None if not np.isfinite(truth[i]) else float(truth[i])) for i,p in enumerate(prediction)]
    # Persistence occurs only after the complete schema, replay and metrics succeed.
    store = ArtifactStore(root)
    source = store.ingest_bytes(raw, metadata=ArtifactMetadata(media_type=media_type, source_kind="external", original_name=filename))
    result = ExternalPrediction(run_id=run.run_id, model_kind=run.model_kind, task=run.task,
        adapter_identity=adapter.descriptor.identity.canonical_key, model_artifact_sha256=run.model_artifact_sha256,
        preprocessing_artifact_sha256=run.preprocessing_artifact_sha256, transform_pipeline_id=run.transform_pipeline_id,
        pipeline_identity=pipeline_identity, training_dataset_fingerprint=run.dataset_fingerprint,
        input_sha256=source.sha256, input_filename=filename, input_format=source_format,
        feature_order=run.feature_columns, target=run.target, has_target=has_target,
        labelled_count=int(np.isfinite(truth).sum()), row_count=len(rows), missing_feature_counts=missing,
        unknown_category_counts=unknown, metrics=metrics, rows=rows)
    saved = store.ingest_bytes(result.model_dump_json().encode("utf-8"), metadata=ArtifactMetadata(
        media_type=MEDIA_TYPE, source_kind="generated", original_name=f"external-prediction-{result.prediction_id}.json",
        parent_artifacts=list(dict.fromkeys([source.sha256, run.model_artifact_sha256, run.preprocessing_artifact_sha256])),
        producer={"component":"ruflex.application.external_prediction", "version":"1"}))
    return ExternalPredictionReceipt(artifact_sha256=saved.sha256, result=result)


def load_external_prediction(root: Path, digest: str) -> ExternalPredictionReceipt:
    store = ArtifactStore(root)
    ref = ArtifactRef(sha256=digest)
    with store.open(ref) as handle:
        data = handle.read()
    record = store._read_matching_record(ref, len(data))
    if record.media_type != MEDIA_TYPE or record.source_kind != "generated":
        raise ValueError("Artifact is not an external prediction result.")
    result = ExternalPrediction.model_validate_json(data)
    parents = {result.input_sha256, result.model_artifact_sha256, result.preprocessing_artifact_sha256}
    if parents != set(record.parent_artifacts):
        raise ValueError("External prediction provenance binding is invalid.")

    # A content-addressed result can still contain a wrong run identity. Bind
    # it to the saved run and transform without fitting, predicting, reading
    # the active dataset, or requiring an installed execution adapter.
    from ruflex.application.training import load_training_run
    from ruflex.runtime.contracts import RuntimeIdentity

    # Do not let the existing run loader create a missing runs directory in
    # a read-only history request.
    if not (root / "runs" / f"{result.run_id}.json").is_file():
        raise ValueError("External prediction saved training run is missing.")
    run = load_training_run(root, result.run_id)
    if (run.run_id != result.run_id or run.model_kind != result.model_kind
        or run.task != result.task or run.target != result.target
        or run.feature_columns != result.feature_order
        or run.dataset_fingerprint != result.training_dataset_fingerprint
        or run.model_artifact_sha256 != result.model_artifact_sha256
        or run.preprocessing_artifact_sha256 != result.preprocessing_artifact_sha256
        or run.transform_pipeline_id != result.transform_pipeline_id
        or not run.dataset_artifact_sha256 or result.input_sha256 == run.dataset_artifact_sha256):
        raise ValueError("External prediction does not match its saved training run.")
    identity = RuntimeIdentity(key=run.adapter_key, version=run.adapter_version,
                               provider=run.adapter_provider, kind=run.adapter_kind)
    if identity.canonical_key != result.adapter_identity:
        raise ValueError("External prediction adapter identity does not match its saved training run.")
    pipeline_id = UUID(result.transform_pipeline_id)
    # The existing loader creates its directory if absent. For a history read,
    # fail closed before calling it when the persisted directory is missing.
    if not (root / "data" / "transforms" / f"{pipeline_id}.json").is_file():
        raise ValueError("External prediction frozen transform is missing.")
    pipeline = load_frozen_transform_pipeline_contract(root, pipeline_id, dataset_fingerprint=result.training_dataset_fingerprint)
    if (pipeline.pipeline_identity != result.pipeline_identity
        or pipeline.preprocessing_artifact_sha256 != result.preprocessing_artifact_sha256
        or pipeline.feature_order != result.feature_order
        or pipeline.split_contract_id != run.split.split_contract_id):
        raise ValueError("External prediction frozen transform binding is invalid.")
    for parent in sorted(parents):
        verification = store.verify(ArtifactRef(sha256=parent))
        if not verification.valid:
            raise ArtifactIntegrityError(f"External prediction parent {parent}: {verification.message}")
    return ExternalPredictionReceipt(artifact_sha256=digest, result=result)


def list_external_predictions(root: Path) -> list[ExternalPredictionSummary]:
    items = []
    for record in ArtifactStore(root).list_records():
        if record.media_type != MEDIA_TYPE:
            continue
        result = load_external_prediction(root, record.sha256).result
        items.append(ExternalPredictionSummary(artifact_sha256=record.sha256, prediction_id=result.prediction_id,
            created_at=result.created_at, run_id=result.run_id, model_kind=result.model_kind,
            input_filename=result.input_filename, row_count=result.row_count))
    return sorted(items, key=lambda x: x.created_at, reverse=True)


def external_prediction_csv(receipt: ExternalPredictionReceipt) -> str:
    out = StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["row", "prediction", "probability", "truth", "run_id", "model_artifact_sha256", "preprocessing_artifact_sha256", "input_sha256", "result_artifact_sha256", "purpose"])
    result = receipt.result
    for row in result.rows:
        writer.writerow([row.row, row.prediction, row.probability, row.truth, result.run_id, result.model_artifact_sha256,
                         result.preprocessing_artifact_sha256, result.input_sha256, receipt.artifact_sha256, result.purpose])
    return out.getvalue()
