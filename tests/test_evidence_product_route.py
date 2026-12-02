from __future__ import annotations

import json
from pathlib import Path
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ruflex.api.main import app
from ruflex.application.jobs import Job, JobStatus, persist_job
from ruflex.application.project_integrity import inspect_project_integrity
from ruflex.domain.demo import ConditionMonitoringDemo
from ruflex.domain.exhaustive import ExhaustiveLabResult


def _frame(rows: int = 48) -> pd.DataFrame:
    records = []
    for index in range(rows):
        temperature = 8.0 + index * 0.65
        torque = 18.0 + (index * 13) % 70
        vibration = 0.1 + ((index * 7) % 20) / 20.0
        target = int(temperature + 0.55 * torque + 8 * vibration > 50)
        records.append({"temperature": temperature, "torque": torque, "vibration": vibration, "target": target})
    return pd.DataFrame(records)


def _project_with_data(client: TestClient, root: Path) -> str:
    session_id = client.post("/api/projects", json={"path": str(root), "name": "Evidence"}).json()["session_id"]
    response = client.post(
        "/api/projects/dataset/confirm",
        json={
            "session_id": session_id,
            "csv_text": _frame().to_csv(index=False),
            "target": "target",
            "task": "binary_classification",
            "id_columns": [],
        },
    )
    assert response.status_code == 200, response.text
    return session_id


def _train(client: TestClient, session_id: str, model_kind: str) -> dict:
    response = client.post(
        "/api/projects/training/run",
        json={
            "session_id": session_id,
            "model_kind": model_kind,
            "seed": 31,
            "max_epochs": 2,
            "learning_rate": 0.05,
            "batch_size": 16,
            "patience": 2,
            "validation_fraction": 0.2,
            "test_fraction": 0.2,
            "max_rules": 4,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_legacy_exhaustive_and_condition_demo_objects_load_with_input_provenance_defaults() -> None:
    legacy_exhaustive = ExhaustiveLabResult.model_validate({
        "kind": "fis_discrete_grid", "exactness_label": "EXACT_ON_DECLARED_DISCRETE_GRID",
        "state_count": 0, "state_estimate": 0, "max_states": 10000, "scientific_note": "legacy",
    })
    legacy_demo = ConditionMonitoringDemo.model_validate({
        "policy_id": "00000000-0000-0000-0000-000000000001", "telemetry": {"x": 1.0},
        "predicted_class": 0, "probability": 0.2, "confidence": 0.8,
        "decision": "REVIEW", "scope_disposition": "UNDECLARED",
    })
    assert legacy_exhaustive.requested_grid_points is None
    assert legacy_demo.metadata == {}
    assert legacy_demo.generalization_contract_id is None


def test_posthoc_occlusion_is_persisted_checked_and_not_mislabeled_exact(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "occlusion"
    session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    sample = {"temperature": 25.0, "torque": 48.0, "vibration": 0.6}

    created = client.post(
        "/api/projects/evidence/explanations/occlusion",
        json={"session_id": session_id, "run_id": run["run_id"], "sample": sample},
    )
    assert created.status_code == 201, created.text
    explanation = created.json()
    assert explanation["epistemic_category"] == "POST-HOC ATTRIBUTION"
    assert explanation["exactness"] == "post_hoc"
    assert explanation["family"] == "occlusion"
    assert explanation["preprocessing_artifact_sha256"] == run["preprocessing_artifact_sha256"]
    assert {item["feature"] for item in explanation["attributions"]} == set(run["feature_columns"])
    assert "not a causal" in explanation["scientific_note"]

    checked = client.post(
        "/api/projects/evidence/explanation-checks",
        json={"session_id": session_id, "explanation_id": explanation["explanation_id"]},
    )
    assert checked.status_code == 201, checked.text
    check = checked.json()
    assert check["status"] == "PASSED_AVAILABLE_CHECKS"
    statuses = {item["name"]: item["status"] for item in check["checks"]}
    assert statuses["model_identity"] == "PASS"
    assert statuses["preprocessing_artifact"] == "PASS"
    assert statuses["feature_order_identity"] == "PASS"
    assert statuses["repeatability"] == "PASS"
    assert statuses["causal_validity"] == "N/A"

    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": False})
    assert reopened.status_code == 200, reopened.text
    reopened_session = reopened.json()["session_id"]
    latest = client.get(f"/api/projects/{reopened_session}/evidence/explanations/latest")
    latest_check = client.get(f"/api/projects/{reopened_session}/evidence/explanation-checks/latest")
    assert latest.status_code == 200 and latest.json()["explanation_id"] == explanation["explanation_id"]
    assert latest_check.status_code == 200 and latest_check.json()["check_id"] == check["check_id"]


def test_explanation_job_persists_local_executor_lifecycle_and_reopens(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "explanation-job"
    session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    started = client.post(
        "/api/projects/evidence/explanation-jobs",
        json={
            "session_id": session_id,
            "run_id": run["run_id"],
            "sample": {"temperature": 25.0, "torque": 48.0, "vibration": 0.6},
            "method": "occlusion",
        },
    )
    assert started.status_code == 202, started.text
    job = started.json()
    assert job["kind"] == "explanation_generation"
    assert job["request"]["run_id"] == run["run_id"]
    for _ in range(100):
        job = client.get(f"/api/projects/{session_id}/evidence/explanation-jobs/{job['job_id']}").json()
        if job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert job["status"] == "succeeded", job
    assert job["progress"] == 1.0
    explanation = client.get(f"/api/projects/{session_id}/evidence/explanations/{job['output']['explanation_id']}")
    assert explanation.status_code == 200
    checked = client.post(
        "/api/projects/evidence/explanation-check-jobs",
        json={"session_id": session_id, "explanation_id": job["output"]["explanation_id"]},
    )
    assert checked.status_code == 202, checked.text
    check_job = checked.json()
    for _ in range(100):
        check_job = client.get(f"/api/projects/{session_id}/evidence/explanation-jobs/{check_job['job_id']}").json()
        if check_job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert check_job["status"] == "succeeded", check_job
    check = client.get(f"/api/projects/{session_id}/evidence/explanation-checks/{check_job['output']['check_id']}")
    assert check.status_code == 200
    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    persisted = client.get(f"/api/projects/{reopened}/evidence/explanation-jobs")
    assert persisted.status_code == 200
    by_id = {item["job_id"]: item for item in persisted.json()}
    assert by_id[job["job_id"]]["output"] == job["output"]
    assert by_id[check_job["job_id"]]["output"] == check_job["output"]
    assert client.get(f"/api/projects/{reopened}/integrity").json()["status"] == "PASS"

    check_job_path = root / "jobs" / f"{check_job['job_id']}.json"
    persisted_check_job = json.loads(check_job_path.read_text(encoding="utf-8"))
    persisted_check_job["output"]["check_id"] = "00000000-0000-0000-0000-000000000000"
    check_job_path.write_text(json.dumps(persisted_check_job), encoding="utf-8")
    report = client.get(f"/api/projects/{reopened}/integrity").json()
    assert report["status"] == "FAIL"
    assert any(issue["code"] == "JOB_OUTPUT_PROVENANCE_MISMATCH" for issue in report["issues"])


def test_queued_evidence_job_can_cancel_without_creating_a_canonical_output(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "queued-cancel"
    session_id = _project_with_data(client, root)
    queued = persist_job(root, Job(kind="explanation_generation", message="Queued for LocalExecutor."))
    cancelled = client.post(f"/api/projects/{session_id}/evidence/jobs/{queued.job_id}/cancel")
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["status"] == "cancelled"
    assert cancelled.json()["output"] == {}
    assert cancelled.json()["finished_at"] is not None
    assert client.post(f"/api/projects/{session_id}/evidence/jobs/{queued.job_id}/cancel").json()["status"] == "cancelled"
    running = persist_job(root, Job(kind="explanation_generation", status=JobStatus.RUNNING))
    rejected = client.post(f"/api/projects/{session_id}/evidence/jobs/{running.job_id}/cancel")
    assert rejected.status_code == 409
    assert "not safely interruptible" in rejected.text


def test_assurance_claim_refuses_an_unbound_claim() -> None:
    from ruflex.domain.assurance import AssuranceClaim
    with pytest.raises(ValidationError):
        AssuranceClaim(statement="Unbound claim", status="SUPPORTED", evidence_ids=[])


def test_behavior_spec_is_revision_bound_persists_and_reopens(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "behavior"
    session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    spec = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": session_id, "run_id": run["run_id"], "name": "Probability range",
        "kind": "output_range", "sample": {"temperature": 25.0, "torque": 48.0, "vibration": 0.6},
        "minimum": 0.0, "maximum": 1.0, "rationale": "Binary probability must be bounded.",
    })
    assert spec.status_code == 201, spec.text
    result = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": spec.json()["spec_id"]})
    assert result.status_code == 201, result.text
    assert result.json()["status"] == "PASS"
    assert result.json()["model_artifact_sha256"] == run["model_artifact_sha256"]
    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    latest = client.get(f"/api/projects/{reopened}/evidence/behavior-specs/latest")
    assert latest.status_code == 200 and latest.json()["result_id"] == result.json()["result_id"]
    specs = client.get(f"/api/projects/{reopened}/evidence/behavior-specs")
    results = client.get(f"/api/projects/{reopened}/evidence/behavior-specs/results")
    assert specs.status_code == 200 and specs.json()[0]["spec_id"] == spec.json()["spec_id"]
    assert results.status_code == 200 and results.json()[0]["result_id"] == result.json()["result_id"]
    assert client.get(f"/api/projects/{reopened}/integrity").json()["status"] == "PASS"
    result_path = root / "evidence" / "behavior-specs" / f"result-{result.json()['result_id']}.json"
    tampered_result = json.loads(result_path.read_text(encoding="utf-8"))
    tampered_result["observed_output"] = 999.0
    result_path.write_text(json.dumps(tampered_result), encoding="utf-8")
    integrity = client.get(f"/api/projects/{reopened}/integrity").json()
    assert integrity["status"] == "FAIL"
    assert any(issue["code"] == "BEHAVIOR_RESULT_PROVENANCE_MISMATCH" for issue in integrity["issues"])
    assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": reopened})
    assert assurance.status_code == 201
    assert next(gate for gate in assurance.json()["gates"] if gate["key"] == "behavior_specs")["status"] == "FAIL"
    invalid_pair = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": reopened, "run_id": run["run_id"], "name": "Incomplete pair", "kind": "monotonic_pair",
        "sample": {"temperature": 25.0, "torque": 48.0, "vibration": 0.6}, "expected_direction": "nondecreasing",
        "rationale": "A pair must have two explicit cases.",
    })
    assert invalid_pair.status_code == 422
    readonly = client.post("/api/projects/open", json={"path": str(root), "read_only": True}).json()["session_id"]
    denied = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": readonly, "spec_id": spec.json()["spec_id"]})
    assert denied.status_code == 403


def test_fis_behavior_spec_integrity_requires_exact_persisted_revision(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "fis-behavior-integrity"
    session_id = _project_with_data(client, root)
    fis = client.post("/api/projects/fis/default", json={"session_id": session_id, "name": "Bound behavior FIS"})
    assert fis.status_code == 201, fis.text
    spec = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": session_id,
        "fis_id": fis.json()["fis_id"],
        "name": "FIS output range",
        "kind": "output_range",
        "sample": {"temperature": 25.0, "torque": 48.0, "vibration": 0.6},
        "minimum": 0.0,
        "maximum": 100.0,
        "rationale": "The output remains inside the declared range.",
    })
    assert spec.status_code == 201, spec.text
    result = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": spec.json()["spec_id"]})
    assert result.status_code == 201, result.text
    assert client.get(f"/api/projects/{session_id}/integrity").json()["status"] == "PASS"
    spec_path = root / "evidence" / "behavior-specs" / f"{spec.json()['spec_id']}.json"
    tampered = json.loads(spec_path.read_text(encoding="utf-8"))
    tampered["fis_semantic_hash"] = "0" * 64
    spec_path.write_text(json.dumps(tampered), encoding="utf-8")
    report = client.get(f"/api/projects/{session_id}/integrity").json()
    assert report["status"] == "FAIL"
    assert any(issue["code"] == "BEHAVIOR_EVIDENCE_PROVENANCE_MISMATCH" for issue in report["issues"])
    assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id})
    assert assurance.status_code == 201
    assert next(gate for gate in assurance.json()["gates"] if gate["key"] == "behavior_specs")["status"] == "FAIL"


def test_fis_behavior_result_persists_exact_trace_and_rejects_trace_tampering(tmp_path: Path) -> None:
    import hashlib
    import shutil
    from ruflex.application.project_integrity import inspect_project_integrity
    from ruflex.application.verification_bundle import validate_verification_bundle

    client = TestClient(app)
    root = tmp_path / "fis-behavior-trace"
    session_id = _project_with_data(client, root)
    fis = client.post("/api/projects/fis/default", json={"session_id": session_id, "name": "Traced behavior FIS"}).json()
    spec = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": session_id, "fis_id": fis["fis_id"], "name": "Out-of-range FIS output",
        "kind": "output_range", "sample": {"temperature": 25.0, "torque": 48.0, "vibration": 0.6},
        "minimum": 200.0, "maximum": 300.0, "rationale": "Exercise a persisted failure trace.",
    })
    assert spec.status_code == 201, spec.text
    response = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": spec.json()["spec_id"]})
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["schema_version"] == 2 and result["status"] == "FAIL"
    assert list(result["exact_fis_traces"]) == ["primary"]
    trace = result["exact_fis_traces"]["primary"]
    assert trace["input_values"] == spec.json()["sample"]
    assert trace["semantic_hash"] == fis["semantic_hash"]
    assert trace["final_output"] == result["observed_output"]
    assert client.get(f"/api/projects/{session_id}/integrity").json()["status"] == "PASS"
    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": True}).json()["session_id"]
    assert client.get(f"/api/projects/{reopened}/evidence/behavior-specs/latest").json()["exact_fis_traces"] == result["exact_fis_traces"]
    writable = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": writable}).status_code == 201
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": writable}).json()
    extracted = tmp_path / "fis-behavior-bundle"
    shutil.unpack_archive(bundle["path"], extracted, "zip")
    assert validate_verification_bundle(extracted).status == "PASS"

    result_path = root / "evidence" / "behavior-specs" / f"result-{result['result_id']}.json"
    tampered = json.loads(result_path.read_text(encoding="utf-8"))
    tampered["exact_fis_traces"]["primary"]["input_values"]["temperature"] = 99.0
    result_path.write_text(json.dumps(tampered), encoding="utf-8")
    integrity = inspect_project_integrity(root)
    assert integrity.status == "FAIL"
    assert any(issue.code == "BEHAVIOR_RESULT_PROVENANCE_MISMATCH" for issue in integrity.issues)
    tampered_assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": writable})
    assert tampered_assurance.status_code == 201
    assert next(gate for gate in tampered_assurance.json()["gates"] if gate["key"] == "project_integrity")["status"] == "FAIL"

    bundled_result_path = extracted / "evidence" / "behavior-specs" / f"result-{result['result_id']}.json"
    bundled_result_path.write_text(json.dumps(tampered), encoding="utf-8")
    manifest_path = extracted / "verification-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = bundled_result_path.relative_to(extracted).as_posix()
    manifest["checksums"][relative] = hashlib.sha256(bundled_result_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    portable = validate_verification_bundle(extracted)
    assert portable.status == "FAIL"
    assert any("exact FIS trace provenance" in error for error in portable.errors)

    legacy_root = tmp_path / "legacy-fis-behavior"
    shutil.copytree(root, legacy_root)
    legacy_result_path = legacy_root / "evidence" / "behavior-specs" / f"result-{result['result_id']}.json"
    legacy = json.loads(legacy_result_path.read_text(encoding="utf-8"))
    legacy["exact_fis_traces"] = {}
    from ruflex.domain.behavior import BehaviorSpecResult
    with pytest.raises(ValidationError):
        BehaviorSpecResult.model_validate(legacy)  # v2 cannot silently lose its trace
    legacy["schema_version"] = 1
    legacy_result_path.write_text(json.dumps(legacy), encoding="utf-8")
    legacy_integrity = inspect_project_integrity(legacy_root)
    assert legacy_integrity.status == "WARN"
    assert any(issue.code == "BEHAVIOR_RESULT_LEGACY_TRACE_UNAVAILABLE" for issue in legacy_integrity.issues)


def test_fis_behavior_pair_and_batch_keep_each_exact_input_trace(tmp_path: Path) -> None:
    client = TestClient(app)
    session_id = _project_with_data(client, tmp_path / "fis-behavior-multitrace")
    fis = client.post("/api/projects/fis/default", json={"session_id": session_id, "name": "Multi-trace FIS"}).json()
    sample = {"temperature": 25.0, "torque": 48.0, "vibration": 0.6}
    comparison = {"temperature": 28.0, "torque": 50.0, "vibration": 0.7}
    pair = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": session_id, "fis_id": fis["fis_id"], "name": "Pair trace", "kind": "invariance_pair",
        "sample": sample, "comparison_sample": comparison, "rationale": "Both exact computations must remain inspectable.",
    }).json()
    pair_result = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": pair["spec_id"]})
    assert pair_result.status_code == 201, pair_result.text
    traces = pair_result.json()["exact_fis_traces"]
    assert set(traces) == {"primary", "comparison"}
    assert traces["primary"]["input_values"] == sample
    assert traces["comparison"]["input_values"] == comparison
    assert traces["comparison"]["final_output"] == pair_result.json()["comparison_output"]

    batch = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": session_id, "fis_id": fis["fis_id"], "name": "Batch trace", "kind": "batch_regression_suite",
        "sample": sample, "cases": [
            {"name": "first", "sample": sample, "minimum": 0.0, "maximum": 1.0},
            {"name": "second", "sample": comparison, "minimum": 0.0, "maximum": 1.0},
        ], "rationale": "Each named case keeps its own exact computation.",
    }).json()
    batch_result = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": batch["spec_id"]})
    assert batch_result.status_code == 201, batch_result.text
    traces = batch_result.json()["exact_fis_traces"]
    assert set(traces) == {"case:0", "case:1"}
    assert traces["case:0"]["input_values"] == sample
    assert traces["case:1"]["input_values"] == comparison
    assert [traces[f"case:{index}"]["final_output"] for index in range(2)] == [item["output"] for item in batch_result.json()["observations"]]
    assert client.get(f"/api/projects/{session_id}/integrity").json()["status"] == "PASS"


def test_behavior_revision_comparison_is_persisted_and_rejects_changed_requirements(tmp_path: Path) -> None:
    client = TestClient(app); root = tmp_path / "behavior-comparison"; session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    payload = {"session_id": session_id, "run_id": run["run_id"], "name": "Probability range", "kind": "output_range", "sample": {"temperature": 25.0, "torque": 48.0, "vibration": .6}, "minimum": 0.0, "maximum": 1.0, "rationale": "Binary probability must be bounded."}
    first = client.post("/api/projects/evidence/behavior-specs", json=payload); second = client.post("/api/projects/evidence/behavior-specs", json=payload)
    assert first.status_code == second.status_code == 201
    baseline = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": first.json()["spec_id"]})
    candidate = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": second.json()["spec_id"]})
    compared = client.post("/api/projects/evidence/behavior-specs/compare", json={"session_id": session_id, "baseline_result_id": baseline.json()["result_id"], "candidate_result_id": candidate.json()["result_id"]})
    assert compared.status_code == 201, compared.text
    assert compared.json()["transition"] == "PASS_TO_PASS"
    assert client.get(f"/api/projects/{session_id}/evidence/behavior-specs/comparisons").json()[0]["comparison_id"] == compared.json()["comparison_id"]
    assert client.get(f"/api/projects/{session_id}/integrity").json()["status"] == "PASS"
    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    assert len(client.get(f"/api/projects/{reopened}/evidence/behavior-specs").json()) == 2
    assert client.get(f"/api/projects/{reopened}/evidence/behavior-specs/comparisons").json()[0]["comparison_id"] == compared.json()["comparison_id"]
    assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": reopened})
    assert assurance.status_code == 201
    assert next(gate for gate in assurance.json()["gates"] if gate["key"] == "behavior_revision_comparisons")["status"] == "PASS"
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": reopened})
    assert bundle.status_code == 201
    from ruflex.application.verification_bundle import validate_verification_bundle
    assert validate_verification_bundle(Path(bundle.json()["path"])).status == "PASS"
    readonly = client.post("/api/projects/open", json={"path": str(root), "read_only": True}).json()["session_id"]
    assert client.post("/api/projects/evidence/behavior-specs/compare", json={"session_id": readonly, "baseline_result_id": baseline.json()["result_id"], "candidate_result_id": candidate.json()["result_id"]}).status_code == 403
    changed = client.post("/api/projects/evidence/behavior-specs", json={**payload, "session_id": reopened, "name": "Changed requirement", "maximum": .9})
    changed_result = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": reopened, "spec_id": changed.json()["spec_id"]})
    rejected = client.post("/api/projects/evidence/behavior-specs/compare", json={"session_id": reopened, "baseline_result_id": baseline.json()["result_id"], "candidate_result_id": changed_result.json()["result_id"]})
    assert rejected.status_code == 422
    comparison_path = root / "evidence" / "behavior-specs" / f"comparison-{compared.json()['comparison_id']}.json"
    corrupted = json.loads(comparison_path.read_text()); corrupted["baseline_binding"] = "unbound"
    comparison_path.write_text(json.dumps(corrupted))
    assert client.get(f"/api/projects/{reopened}/integrity").json()["status"] == "FAIL"
    corrupt_assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": reopened})
    assert corrupt_assurance.status_code == 201
    assert next(gate for gate in corrupt_assurance.json()["gates"] if gate["key"] == "behavior_revision_comparisons")["status"] == "FAIL"


def test_extended_behavior_specs_persist_pair_and_batch_observations(tmp_path: Path) -> None:
    client = TestClient(app); root = tmp_path / "extended-behavior"; session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    sample = {"temperature": 25.0, "torque": 48.0, "vibration": .6}
    pair = {"temperature": 25.1, "torque": 48.0, "vibration": .6}
    bounded = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": session_id, "run_id": run["run_id"], "name": "Bounded perturbation", "kind": "bounded_perturbation", "sample": sample, "comparison_sample": pair, "maximum_delta": 1.0, "rationale": "Small input changes have a bounded declared response.",
    })
    assert bounded.status_code == 201, bounded.text
    assert client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": bounded.json()["spec_id"]}).status_code == 201
    suite = client.post("/api/projects/evidence/behavior-specs", json={
        "session_id": session_id, "run_id": run["run_id"], "name": "Two fixed cases", "kind": "batch_regression_suite", "sample": sample, "minimum": 0.0, "maximum": 1.0,
        "cases": [{"name": "nominal", "sample": sample, "minimum": 0.0, "maximum": 1.0}, {"name": "nearby", "sample": pair, "minimum": 0.0, "maximum": 1.0}], "rationale": "Two named regression cases remain bounded.",
    })
    assert suite.status_code == 201, suite.text
    result = client.post("/api/projects/evidence/behavior-specs/run", json={"session_id": session_id, "spec_id": suite.json()["spec_id"]})
    assert result.status_code == 201, result.text
    assert [item["name"] for item in result.json()["observations"]] == ["nominal", "nearby"]


def test_gradient_boosting_declarative_artifact_supports_posthoc_replay(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "gb-evidence"
    session_id = _project_with_data(client, root)
    run = _train(client, session_id, "gradient_boosting")

    explanation = client.post(
        "/api/projects/evidence/explanations/occlusion",
        json={
            "session_id": session_id,
            "run_id": run["run_id"],
            "sample": {"temperature": 20.0, "torque": 44.0, "vibration": 0.4},
        },
    )
    assert explanation.status_code == 201, explanation.text
    payload = explanation.json()
    assert payload["model_kind"] == "gradient_boosting"
    assert 0.0 <= payload["prediction"] <= 1.0
    assert len(payload["attributions"]) == 3


def test_anfis_gradient_explainers_are_posthoc_train_referenced_and_checkable(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "gradient-evidence"
    session_id = _project_with_data(client, root)
    run = _train(client, session_id, "flat_neuro_fuzzy")
    sample = {"temperature": 24.0, "torque": 42.0, "vibration": 0.5}

    for method, family in [("integrated_gradients", "integrated_gradients"), ("gradient_shap", "gradient_shap")]:
        response = client.post(
            "/api/projects/evidence/explanations",
            json={"session_id": session_id, "run_id": run["run_id"], "sample": sample, "method": method},
        )
        assert response.status_code == 201, response.text
        explanation = response.json()
        assert explanation["family"] == family
        assert explanation["epistemic_category"] == "POST-HOC ATTRIBUTION"
        assert explanation["base_value"] is not None
        assert explanation["completeness_error"] is not None
        assert explanation["completeness_error"] == abs(
            explanation["prediction"] - (explanation["base_value"] + sum(item["attribution"] for item in explanation["attributions"]))
        )
        assert explanation["generation_parameters"]
        assert len(explanation["attributions"]) == len(run["feature_columns"])
        checked = client.post(
            "/api/projects/evidence/explanation-checks",
            json={"session_id": session_id, "explanation_id": explanation["explanation_id"]},
        )
        assert checked.status_code == 201, checked.text
        assert checked.json()["status"] in {"PASSED_AVAILABLE_CHECKS", "WARNING"}
    integrity = inspect_project_integrity(root)
    assert integrity.status == "PASS", integrity.issues


def test_permutation_shap_uses_train_background_and_persists_additivity_evidence(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "shap-evidence"
    session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    response = client.post(
        "/api/projects/evidence/explanations",
        json={
            "session_id": session_id,
            "run_id": run["run_id"],
            "sample": {"temperature": 22.0, "torque": 46.0, "vibration": 0.55},
            "method": "shap",
        },
    )
    assert response.status_code == 201, response.text
    explanation = response.json()
    assert explanation["family"] == "shap"
    assert explanation["method"] == "permutation_shap_train_background"
    assert "train-partition" in explanation["reference_definition"]
    assert explanation["base_value"] is not None
    assert explanation["completeness_error"] < 1e-5
    assert explanation["generation_parameters"]["background_count"] == 24
    assert "max_evals" in explanation["generation_parameters"]
    checked = client.post(
        "/api/projects/evidence/explanation-checks",
        json={"session_id": session_id, "explanation_id": explanation["explanation_id"]},
    )
    assert checked.status_code == 201, checked.text
    assert any(item["name"] == "numerical_completeness" for item in checked.json()["checks"])
    assert {item["category"] for item in checked.json()["checks"]} >= {"provenance_identity", "replay_integrity", "quantitative_quality", "claim_boundary"}
    assert {item["validator_key"] for item in checked.json()["checks"]} == {"native_explanation_validator"}


def test_tree_shap_replays_declarative_tree_models_without_mislabeling_exact_trace(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "tree-shap-evidence"
    session_id = _project_with_data(client, root)
    sample = {"temperature": 23.0, "torque": 51.0, "vibration": 0.45}

    for model_kind in ["decision_tree", "random_forest", "gradient_boosting"]:
        run = _train(client, session_id, model_kind)
        response = client.post(
            "/api/projects/evidence/explanations",
            json={"session_id": session_id, "run_id": run["run_id"], "sample": sample, "method": "tree_shap"},
        )
        assert response.status_code == 201, response.text
        explanation = response.json()
        assert explanation["family"] == "tree_shap"
        assert explanation["method"] == "tree_shap_train_background"
        assert explanation["epistemic_category"] == "POST-HOC ATTRIBUTION"
        assert explanation["exactness"] == "post_hoc"
        assert "train-partition" in explanation["reference_definition"]
        assert explanation["completeness_error"] < 1e-4
        assert explanation["generation_parameters"]["feature_perturbation"] == "tree_path_dependent"
        assert len(explanation["attributions"]) == len(run["feature_columns"])
        if model_kind in {"decision_tree", "random_forest"}:
            assert explanation["output_space"] == "probability"
            assert 0.0 <= explanation["prediction"] <= 1.0
        else:
            assert explanation["output_space"] == "raw_score"
            assert "raw decision score" in explanation["scientific_note"]

        checked = client.post(
            "/api/projects/evidence/explanation-checks",
            json={"session_id": session_id, "explanation_id": explanation["explanation_id"]},
        )
        assert checked.status_code == 201, checked.text
        assert checked.json()["status"] == "PASSED_AVAILABLE_CHECKS"
        assert any(item["name"] == "numerical_completeness" and item["status"] == "PASS" for item in checked.json()["checks"])


def test_cross_run_explanation_reproducibility_persists_and_rejects_incompatible_evidence(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "reproducibility"
    session_id = _project_with_data(client, root)
    left, right = _train(client, session_id, "logistic_regression"), _train(client, session_id, "decision_tree")
    ids: list[str] = []
    for sample in [{"temperature": 22.0, "torque": 46.0, "vibration": 0.55}, {"temperature": 30.0, "torque": 52.0, "vibration": 0.35}]:
        for run in [left, right]:
            response = client.post("/api/projects/evidence/explanations/occlusion", json={"session_id": session_id, "run_id": run["run_id"], "sample": sample})
            assert response.status_code == 201, response.text
            ids.append(response.json()["explanation_id"])
    created = client.post("/api/projects/evidence/explanation-reproducibility", json={"session_id": session_id, "explanation_ids": ids})
    assert created.status_code == 201, created.text
    analysis = created.json()
    assert len(analysis["run_ids"]) == 2 and len(analysis["validation_case_identities"]) > 0
    assert "class_agreement" in analysis["prediction_agreement"]
    assert "mean_sign_agreement" in analysis["explanation_agreement"]
    assert len(analysis["pairwise"]) == 1 and len(analysis["per_feature_variability"]) == 3
    assert "must not be interpreted" in analysis["warnings"][0]
    integrity = inspect_project_integrity(root)
    assert integrity.status == "PASS", integrity.issues
    from ruflex.application.verification_bundle import validate_verification_bundle
    assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id})
    assert assurance.status_code == 201, assurance.text
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id})
    assert bundle.status_code == 201, bundle.text
    portable = validate_verification_bundle(Path(bundle.json()["path"]))
    assert portable.status == "PASS", portable.errors
    assert any("aggregate agreement values are not independently recomputed" in item for item in portable.warnings)
    analysis_path = root / "evidence" / "explanation-reproducibility" / f"{analysis['analysis_id']}.json"
    analysis_payload = json.loads(analysis_path.read_text(encoding="utf-8"))
    original_explanation_ids = list(analysis_payload["explanation_ids"])
    analysis_payload["explanation_ids"][0] = "00000000-0000-0000-0000-000000000001"
    analysis_path.write_text(json.dumps(analysis_payload), encoding="utf-8")
    corrupted_analysis = inspect_project_integrity(root)
    assert any(issue.code == "EXPLANATION_REPRODUCIBILITY_PROVENANCE_MISMATCH" for issue in corrupted_analysis.issues)
    corrupted_assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id})
    assert corrupted_assurance.status_code == 201, corrupted_assurance.text
    repro_gate = next(gate for gate in corrupted_assurance.json()["gates"] if gate["key"] == "explanation_reproducibility")
    assert repro_gate["status"] == "FAIL"
    analysis_payload["explanation_ids"] = original_explanation_ids
    analysis_path.write_text(json.dumps(analysis_payload), encoding="utf-8")
    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    latest = client.get(f"/api/projects/{reopened}/evidence/explanation-reproducibility/latest")
    assert latest.status_code == 200 and latest.json()["analysis_id"] == analysis["analysis_id"]
    exact = client.get(f"/api/projects/{reopened}/evidence/explanation-reproducibility/{analysis['analysis_id']}")
    assert exact.status_code == 200 and exact.json() == analysis
    assert client.post("/api/projects/evidence/explanation-reproducibility", json={"session_id": reopened, "explanation_ids": ids[:3]}).status_code == 422
    incompatible = client.post("/api/projects/evidence/explanations", json={"session_id": reopened, "run_id": left["run_id"], "sample": {"temperature": 22.0, "torque": 46.0, "vibration": 0.55}, "method": "shap"})
    assert incompatible.status_code == 201, incompatible.text
    assert client.post("/api/projects/evidence/explanation-reproducibility", json={"session_id": reopened, "explanation_ids": [ids[0], ids[1], ids[2], incompatible.json()["explanation_id"]]}).status_code == 422


def test_exhaustive_lab_persists_exact_tree_structure_and_declared_fis_grid(tmp_path: Path) -> None:
    client = TestClient(app)
    root = tmp_path / "exhaustive"
    session_id = _project_with_data(client, root)
    tree = _train(client, session_id, "decision_tree")
    tree_result = client.post("/api/projects/evidence/exhaustive-lab", json={"session_id": session_id, "kind": "decision_tree_structure", "run_id": tree["run_id"]})
    assert tree_result.status_code == 201, tree_result.text
    assert tree_result.json()["exactness_label"] == "EXACT_FINITE_STRUCTURE"
    assert tree_result.json()["state_count"] == len(tree_result.json()["paths"])
    assert client.post("/api/projects/evidence/exhaustive-lab", json={"session_id": session_id, "kind": "decision_tree_structure"}).status_code == 422
    fis = client.post("/api/projects/fis/default", json={"session_id": session_id, "name": "grid fis"})
    assert fis.status_code == 201, fis.text
    grid_result = client.post("/api/projects/evidence/exhaustive-lab", json={"session_id": session_id, "kind": "fis_discrete_grid", "grid_points": 3})
    assert grid_result.status_code == 201, grid_result.text
    assert grid_result.json()["exactness_label"] == "EXACT_ON_DECLARED_DISCRETE_GRID"
    assert grid_result.json()["requested_grid_points"] == 3
    assert "does not fully explain" in grid_result.json()["scientific_note"]
    assert inspect_project_integrity(root).status == "PASS"
    from ruflex.application.verification_bundle import validate_verification_bundle
    assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id})
    assert assurance.status_code == 201, assurance.text
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id})
    assert bundle.status_code == 201, bundle.text
    portable = validate_verification_bundle(Path(bundle.json()["path"]))
    assert portable.status == "PASS", portable.errors
    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    latest = client.get(f"/api/projects/{reopened}/evidence/exhaustive-lab/latest")
    assert latest.status_code == 200 and latest.json()["result_id"] == grid_result.json()["result_id"]
    result_path = root / "evidence" / "exhaustive-lab" / f"{grid_result.json()['result_id']}.json"
    tampered = json.loads(result_path.read_text(encoding="utf-8"))
    tampered["fis_semantic_hash"] = "0" * 64
    result_path.write_text(json.dumps(tampered), encoding="utf-8")
    report = inspect_project_integrity(root)
    assert any(issue.code == "EXHAUSTIVE_RESULT_PROVENANCE_MISMATCH" for issue in report.issues)
    assurance = client.post("/api/projects/evidence/assurance-cases", json={"session_id": reopened})
    assert assurance.status_code == 201, assurance.text
    exhaustive_gate = next(gate for gate in assurance.json()["gates"] if gate["key"] == "exhaustive_lab")
    assert exhaustive_gate["status"] == "FAIL"


def test_condition_monitoring_demo_bundle_checks_policy_and_linked_evidence(tmp_path: Path) -> None:
    import hashlib
    import shutil
    from ruflex.application.verification_bundle import validate_verification_bundle

    client = TestClient(app)
    root = tmp_path / "condition-demo-bundle"
    session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    evaluation = client.post("/api/projects/analyses/evaluations", json={"session_id": session_id, "run_id": run["run_id"]})
    assert evaluation.status_code == 201, evaluation.text
    threshold = client.post("/api/projects/analyses/thresholds", json={"session_id": session_id, "evaluation_id": evaluation.json()["evaluation_id"]})
    assert threshold.status_code == 201, threshold.text
    policy = client.post(
        "/api/projects/analyses/selective-policies",
        json={"session_id": session_id, "evaluation_id": evaluation.json()["evaluation_id"], "confidence_cutoff": 0.5, "threshold_id": threshold.json()["threshold_id"]},
    )
    assert policy.status_code == 201, policy.text
    demo = client.post(
        "/api/projects/evidence/condition-monitoring-demo",
        json={"session_id": session_id, "policy_id": policy.json()["policy_id"], "telemetry": {"temperature": 25.0, "torque": 48.0, "vibration": 0.6}},
    )
    assert demo.status_code == 201, demo.text
    reopened = client.post("/api/projects/close", json={"session_id": session_id})
    assert reopened.status_code == 204
    session_id = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    latest = client.get(f"/api/projects/{session_id}/evidence/condition-monitoring-demo/latest")
    assert latest.status_code == 200 and latest.json()["demo_id"] == demo.json()["demo_id"]
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id}).status_code == 201
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id})
    assert bundle.status_code == 201, bundle.text
    portable = validate_verification_bundle(Path(bundle.json()["path"]))
    assert portable.status == "PASS", portable.errors
    extracted = tmp_path / "condition-demo-extracted"
    shutil.unpack_archive(bundle.json()["path"], extracted, "zip")
    demo_path = extracted / "evidence" / "condition-monitoring-demo" / f"{demo.json()['demo_id']}.json"
    changed = json.loads(demo_path.read_text(encoding="utf-8"))
    changed["probability"] = 0.01 if changed["probability"] > 0.5 else 0.99
    demo_path.write_text(json.dumps(changed), encoding="utf-8")
    manifest_path = extracted / "verification-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = demo_path.relative_to(extracted).as_posix()
    manifest["checksums"][relative] = hashlib.sha256(demo_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    invalid = validate_verification_bundle(extracted)
    assert invalid.status == "FAIL"
    assert any("Condition-monitoring demo" in error for error in invalid.errors), invalid.errors


def test_assurance_case_is_persisted_independent_gate_evidence(tmp_path: Path) -> None:
    client = TestClient(app); root = tmp_path / "assurance"; session_id = _project_with_data(client, root)
    fis = client.post("/api/projects/fis/default", json={"session_id": session_id, "name": "bundle centroid fis"})
    assert fis.status_code == 201, fis.text
    created = client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id})
    assert created.status_code == 201, created.text
    case = created.json(); assert "trust" not in case and any(gate["key"] == "dataset_contract" and gate["status"] == "PASS" for gate in case["gates"])
    assert case["claims"] and all(claim["evidence_ids"] for claim in case["claims"])
    assert any(gate["status"] == "NOT_AVAILABLE" for gate in case["gates"])
    assert client.post("/api/projects/close", json={"session_id": session_id}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    assert client.get(f"/api/projects/{reopened}/evidence/assurance-cases/latest").json()["assurance_id"] == case["assurance_id"]
    readonly = client.post("/api/projects/open", json={"path": str(root), "read_only": True}).json()["session_id"]
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": readonly}).status_code == 403
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": reopened})
    assert bundle.status_code == 201, bundle.text
    import zipfile
    with zipfile.ZipFile(bundle.json()["path"]) as archive:
        names = archive.namelist(); assert "verification-manifest.json" in names and "assurance-summary.json" in names and "project.yaml" in names and "lineage.json" in names
        import hashlib, json
        manifest = json.loads(archive.read("verification-manifest.json"))
        assert all(hashlib.sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest["checksums"].items())
        assert archive.read("verification-manifest.sha256").decode().split()[0] == hashlib.sha256(archive.read("verification-manifest.json")).hexdigest()
        assert not any(name.endswith((".pkl", ".joblib")) or "node_modules" in name for name in names)
        fis_entries = [name for name in names if name.startswith("models/fis/") and name.endswith(".json")]
        assert fis_entries
        exported_fis = json.loads(archive.read(fis_entries[0]))
        assert exported_fis["operators"]["centroid_sampling"] == "midpoint_cells"


def test_assurance_and_bundle_jobs_persist_the_selected_execution_backend(tmp_path: Path) -> None:
    """All asynchronous evidence operations carry backend provenance, not only XAI jobs."""
    client = TestClient(app)
    root = tmp_path / "evidence-backend-provenance"
    session_id = _project_with_data(client, root)

    assurance = client.post(
        "/api/projects/evidence/assurance-jobs",
        json={"session_id": session_id, "execution_backend_key": "local_executor"},
    )
    assert assurance.status_code == 202, assurance.text
    assurance_job = assurance.json()
    assert assurance_job["execution_backend_key"] == "local_executor"
    assert assurance_job["execution_backend_provider"] == "ruflex.builtin"

    for _ in range(100):
        assurance_job = client.get(f"/api/projects/{session_id}/evidence/explanation-jobs/{assurance_job['job_id']}").json()
        if assurance_job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert assurance_job["status"] == "succeeded", assurance_job

    bundle = client.post(
        "/api/projects/evidence/verification-bundle-jobs",
        json={"session_id": session_id, "execution_backend_key": "local_executor"},
    )
    assert bundle.status_code == 202, bundle.text
    assert bundle.json()["execution_backend_key"] == "local_executor"
    bundle_job = bundle.json()
    for _ in range(100):
        bundle_job = client.get(f"/api/projects/{session_id}/evidence/explanation-jobs/{bundle_job['job_id']}").json()
        if bundle_job["status"] not in {"queued", "running"}:
            break
        time.sleep(0.02)
    assert bundle_job["status"] == "succeeded", bundle_job
    assert client.get(f"/api/projects/{session_id}/integrity").json()["status"] == "PASS"

    bundle_job_path = root / "jobs" / f"{bundle_job['job_id']}.json"
    persisted_bundle_job = json.loads(bundle_job_path.read_text(encoding="utf-8"))
    persisted_bundle_job["output"]["bundle_id"] = "00000000-0000-0000-0000-000000000000"
    bundle_job_path.write_text(json.dumps(persisted_bundle_job), encoding="utf-8")
    report = client.get(f"/api/projects/{session_id}/integrity").json()
    assert report["status"] == "FAIL"
    assert any(issue["code"] == "JOB_OUTPUT_PROVENANCE_MISMATCH" for issue in report["issues"])

    unknown = client.post(
        "/api/projects/evidence/assurance-jobs",
        json={"session_id": session_id, "execution_backend_key": "missing_backend"},
    )
    assert unknown.status_code == 422
    assert "RUNTIME_NOT_FOUND" in unknown.text


def test_verification_bundle_validates_portably_and_fails_closed_on_tampering(tmp_path: Path) -> None:
    import hashlib
    from ruflex.application.verification_bundle import validate_verification_bundle
    from ruflex.sdk.studio import validate_bundle
    import shutil

    client = TestClient(app); root = tmp_path / "portable-bundle"; session_id = _project_with_data(client, root)
    assert client.post("/api/projects/fis/default", json={"session_id": session_id, "name": "portable bundle fis"}).status_code == 201
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id}).status_code == 201
    exported = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id})
    assert exported.status_code == 201, exported.text
    bundle_path = Path(exported.json()["path"])
    valid = validate_verification_bundle(bundle_path)
    assert valid.status == "PASS", valid.errors
    bundle_id = exported.json()["bundle_id"]
    downloaded = client.get(f"/api/projects/{session_id}/evidence/verification-bundles/{bundle_id}/download")
    assert downloaded.status_code == 200, downloaded.text
    assert downloaded.headers["content-type"] == "application/zip"
    assert downloaded.content == bundle_path.read_bytes()
    assert hashlib.sha256(downloaded.content).hexdigest() == exported.json()["sha256"]
    client.post("/api/projects/close", json={"session_id": session_id})
    reopened = client.post("/api/projects/open", json={"path": str(root), "read_only": True}).json()["session_id"]
    assert client.get(f"/api/projects/{reopened}/evidence/verification-bundles/{bundle_id}/download").content == downloaded.content
    assert client.get(f"/api/projects/{reopened}/evidence/verification-bundles/{'0' * 8}-0000-0000-0000-000000000000/download").status_code == 404
    api_valid = client.post("/api/verification-bundles/validate", json={"path": str(bundle_path)})
    assert api_valid.status_code == 200 and api_valid.json()["status"] == "PASS"
    assert validate_bundle(bundle_path).status == "PASS"
    bundle_path.write_bytes(bundle_path.read_bytes() + b"tampered")
    rejected = client.get(f"/api/projects/{reopened}/evidence/verification-bundles/{bundle_id}/download")
    assert rejected.status_code == 409
    bundle_path.write_bytes(downloaded.content)
    writable = client.post("/api/projects/open", json={"path": str(root), "read_only": False}).json()["session_id"]
    second = client.post("/api/projects/evidence/verification-bundles", json={"session_id": writable})
    assert second.status_code == 201, second.text
    assert second.json()["bundle_id"] != bundle_id
    assert second.json()["path"] != str(bundle_path)
    assert client.get(f"/api/projects/{reopened}/evidence/verification-bundles/{bundle_id}/download").content == downloaded.content
    assert client.get(f"/api/projects/{writable}/integrity").json()["status"] == "PASS"
    extracted = tmp_path / "fresh-root"; shutil.unpack_archive(bundle_path, extracted, "zip")
    assert validate_verification_bundle(extracted).status == "PASS"
    report_copy = tmp_path / "report-tamper"
    shutil.copytree(extracted, report_copy)
    report_path = report_copy / "report.md"
    report_path.write_text(report_path.read_text(encoding="utf-8") + "\nUnsupported PASS claim.\n", encoding="utf-8")
    report_manifest_path = report_copy / "verification-manifest.json"
    report_manifest = json.loads(report_manifest_path.read_text(encoding="utf-8"))
    report_relative = report_path.relative_to(report_copy).as_posix()
    report_manifest["checksums"][report_relative] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    report_manifest_bytes = json.dumps(report_manifest, indent=2, sort_keys=True).encode()
    report_manifest_path.write_bytes(report_manifest_bytes)
    (report_copy / "verification-manifest.sha256").write_text(f"{hashlib.sha256(report_manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    invalid_report = validate_verification_bundle(report_copy)
    assert invalid_report.status == "FAIL"
    assert any("report.md does not match" in error for error in invalid_report.errors)
    no_assurance = tmp_path / "missing-assurance"
    shutil.copytree(extracted, no_assurance)
    assurance_dir = no_assurance / "evidence" / "assurance"
    for assurance_file in assurance_dir.glob("*.json"):
        assurance_file.unlink()
    summary_path = no_assurance / "assurance-summary.json"
    summary_path.unlink()
    missing_manifest_path = no_assurance / "verification-manifest.json"
    missing_manifest = json.loads(missing_manifest_path.read_text(encoding="utf-8"))
    missing_manifest["checksums"] = {
        name: digest for name, digest in missing_manifest["checksums"].items()
        if name != "assurance-summary.json" and not name.startswith("evidence/assurance/")
    }
    missing_manifest_bytes = json.dumps(missing_manifest, indent=2, sort_keys=True).encode()
    missing_manifest_path.write_bytes(missing_manifest_bytes)
    (no_assurance / "verification-manifest.sha256").write_text(f"{hashlib.sha256(missing_manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    invalid_assurance = validate_verification_bundle(no_assurance)
    assert invalid_assurance.status == "FAIL"
    assert any("No typed AssuranceCase" in error for error in invalid_assurance.errors)
    contract = extracted / "data" / "dataset-contract.json"
    contract.write_text('{"tampered": true}', encoding="utf-8")
    invalid = validate_verification_bundle(extracted)
    assert invalid.status == "FAIL"
    assert any("Checksum mismatch" in error for error in invalid.errors)
    api_invalid = client.post("/api/verification-bundles/validate", json={"path": str(extracted)})
    assert api_invalid.status_code == 200 and api_invalid.json()["status"] == "FAIL"


def test_verification_bundle_rejects_rechecksumming_broken_provenance(tmp_path: Path) -> None:
    from ruflex.application.verification_bundle import validate_verification_bundle
    import hashlib
    import json
    import shutil

    client = TestClient(app); root = tmp_path / "broken-provenance"; session_id = _project_with_data(client, root)
    run = _train(client, session_id, "logistic_regression")
    explanation = client.post("/api/projects/evidence/explanations/occlusion", json={"session_id": session_id, "run_id": run["run_id"], "sample": {"temperature": 25.0, "torque": 48.0, "vibration": 0.6}})
    assert explanation.status_code == 201, explanation.text
    assert client.post("/api/projects/evidence/explanation-checks", json={"session_id": session_id, "explanation_id": explanation.json()["explanation_id"]}).status_code == 201
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id}).status_code == 201
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id}).json()
    extracted = tmp_path / "rebuilt-broken"; shutil.unpack_archive(bundle["path"], extracted, "zip")
    check_path = next((extracted / "evidence" / "explanation-checks").glob("*.json"))
    changed = json.loads(check_path.read_text(encoding="utf-8")); changed["run_id"] = "00000000-0000-0000-0000-000000000001"
    check_path.write_text(json.dumps(changed), encoding="utf-8")
    manifest_path = extracted / "verification-manifest.json"; manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = check_path.relative_to(extracted).as_posix(); manifest["checksums"][relative] = hashlib.sha256(check_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode(); manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    invalid = validate_verification_bundle(extracted)
    assert invalid.status == "FAIL"
    assert any("broken evidence provenance" in error for error in invalid.errors)

    changed["run_id"] = explanation.json()["run_id"]
    changed["status"] = "FAILED" if changed["status"] != "FAILED" else "PASSED_AVAILABLE_CHECKS"
    check_path.write_text(json.dumps(changed), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["checksums"][relative] = hashlib.sha256(check_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    invalid_summary = validate_verification_bundle(extracted)
    assert invalid_summary.status == "FAIL"
    assert any("summary or deterministic contract-derived checks" in error for error in invalid_summary.errors)

    changed["status"] = (
        "FAILED" if any(item["status"] == "FAIL" for item in changed["checks"])
        else "WARNING" if any(item["status"] == "WARN" for item in changed["checks"])
        else "PASSED_AVAILABLE_CHECKS"
    )
    check_path.write_text(json.dumps(changed), encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["checksums"][relative] = hashlib.sha256(check_path.read_bytes()).hexdigest()
    explanation_path = extracted / "evidence" / "explanations" / f"{explanation.json()['explanation_id']}.json"
    changed_explanation = json.loads(explanation_path.read_text(encoding="utf-8"))
    changed_explanation["target"] = "forged-target"
    explanation_path.write_text(json.dumps(changed_explanation), encoding="utf-8")
    explanation_relative = explanation_path.relative_to(extracted).as_posix()
    manifest["checksums"][explanation_relative] = hashlib.sha256(explanation_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    invalid_contract = validate_verification_bundle(extracted)
    assert invalid_contract.status == "FAIL"
    assert any("does not match its frozen model" in error for error in invalid_contract.errors)


def test_verification_bundle_rejects_rechecksummed_transform_pipeline_tampering(tmp_path: Path) -> None:
    from ruflex.application.verification_bundle import validate_verification_bundle
    import hashlib
    import json
    import shutil

    client = TestClient(app); root = tmp_path / "transform-bundle"; session_id = _project_with_data(client, root)
    _train(client, session_id, "logistic_regression")
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id}).status_code == 201
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id}).json()
    extracted = tmp_path / "transform-bundle-extracted"; shutil.unpack_archive(bundle["path"], extracted, "zip")
    pipeline_path = next((extracted / "data" / "transforms").glob("*.json"))
    payload = json.loads(pipeline_path.read_text(encoding="utf-8")); payload["feature_order"] = ["tampered"]
    pipeline_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest_path = extracted / "verification-manifest.json"; manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = pipeline_path.relative_to(extracted).as_posix(); manifest["checksums"][relative] = hashlib.sha256(pipeline_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode(); manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8")
    invalid = validate_verification_bundle(extracted)
    assert invalid.status == "FAIL"
    assert any("TransformPipelineContract" in error for error in invalid.errors)


@pytest.mark.parametrize(
    ("field", "expected_reason"),
    [("split_contract_id", "references missing SplitContract"), ("transform_pipeline_id", "references missing TransformPipelineContract")],
)
def test_verification_bundle_rejects_rechecksummed_dangling_leakage_audit_links(tmp_path: Path, field: str, expected_reason: str) -> None:
    from ruflex.application.verification_bundle import validate_verification_bundle
    import hashlib
    import shutil

    client = TestClient(app)
    root = tmp_path / f"broken-audit-{field}"
    session_id = _project_with_data(client, root)
    _train(client, session_id, "logistic_regression")
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id}).status_code == 201
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id}).json()
    extracted = tmp_path / f"extracted-{field}"
    shutil.unpack_archive(bundle["path"], extracted, "zip")
    audit_path = next((extracted / "data" / "leakage-audits").glob("*.json"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit[field] = "00000000-0000-0000-0000-000000000001"
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    manifest_path = extracted / "verification-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = audit_path.relative_to(extracted).as_posix()
    manifest["checksums"][relative] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(
        f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8"
    )

    invalid = validate_verification_bundle(extracted)
    assert invalid.status == "FAIL"
    assert any("LeakageAuditReport" in error and expected_reason in error for error in invalid.errors)


def test_assurance_never_passes_malformed_or_failed_behavior_evidence(tmp_path: Path) -> None:
    client = TestClient(app); root = tmp_path / "assurance-negative"; session_id = _project_with_data(client, root)
    malformed = root / "evidence" / "behavior-specs" / "00000000-0000-0000-0000-000000000001.json"
    malformed.parent.mkdir(parents=True, exist_ok=True); malformed.write_text("{not json", encoding="utf-8")
    created = client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id})
    assert created.status_code == 201
    behavior_gate = next(gate for gate in created.json()["gates"] if gate["key"] == "behavior_specs")
    assert behavior_gate["status"] == "FAIL"
    integrity_gate = next(gate for gate in created.json()["gates"] if gate["key"] == "project_integrity")
    assert integrity_gate["status"] == "FAIL"


def test_verification_bundle_rejects_rechecksummed_comparison_metrics(tmp_path: Path) -> None:
    import hashlib
    import json
    import shutil
    from ruflex.application.verification_bundle import validate_verification_bundle

    client = TestClient(app)
    session_id = _project_with_data(client, tmp_path / "comparison-bundle")
    left = _train(client, session_id, "logistic_regression")
    right = _train(client, session_id, "logistic_regression")
    comparison_response = client.post(
        "/api/projects/analyses/comparisons",
        json={"session_id": session_id, "run_ids": [left["run_id"], right["run_id"]]},
    )
    assert comparison_response.status_code == 201, comparison_response.text
    assert client.post("/api/projects/evidence/assurance-cases", json={"session_id": session_id}).status_code == 201
    bundle = client.post("/api/projects/evidence/verification-bundles", json={"session_id": session_id}).json()
    extracted = tmp_path / "comparison-bundle-extracted"
    shutil.unpack_archive(bundle["path"], extracted, "zip")
    comparison_path = extracted / "analyses" / "comparisons" / f"{comparison_response.json()['comparison_id']}.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    metric_row = next(row for row in comparison["metric_rows"] if row.get("subject_type") == "training_run")
    metric_row["f1"] = 0.0 if metric_row["f1"] != 0.0 else 1.0
    comparison_path.write_text(json.dumps(comparison), encoding="utf-8")
    manifest_path = extracted / "verification-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    relative = comparison_path.relative_to(extracted).as_posix()
    manifest["checksums"][relative] = hashlib.sha256(comparison_path.read_bytes()).hexdigest()
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode()
    manifest_path.write_bytes(manifest_bytes)
    (extracted / "verification-manifest.sha256").write_text(
        f"{hashlib.sha256(manifest_bytes).hexdigest()}  verification-manifest.json\n", encoding="utf-8"
    )
    validation = validate_verification_bundle(extracted)
    assert validation.status == "FAIL"
    # Schema v3 may reject the corrupted candidate suggestion before the
    # cross-object frozen-run check. Both paths must reject this comparison.
    assert any(
        ("Analysis comparison" in error and "frozen validation runs" in error)
        or ("Invalid AnalysisComparison evidence" in error and "candidate suggestion" in error)
        for error in validation.errors
    )


@pytest.mark.parametrize("fault, issue_code", [
    ("model_receipt", "MODEL_ARTIFACT_INVALID"),
    ("preprocessing_blob", "PREPROCESSING_ARTIFACT_INVALID"),
])
def test_verification_bundle_rejects_live_referenced_artifact_damage(tmp_path: Path, fault: str, issue_code: str) -> None:
    """A historical PASS cannot authorize a new export of damaged live evidence."""
    from ruflex.application.artifacts import ArtifactRef, ArtifactStore

    with TestClient(app) as client:
        root = tmp_path / "bundle-live-integrity"
        session_id = _project_with_data(client, root)
        run = _train(client, session_id, "logistic_regression")
        request = {"session_id": session_id}
        endpoint = "/api/projects/evidence/verification-bundles"
        integrity_endpoint = f"/api/projects/{session_id}/integrity"

        def integrity_gate(case):
            return next(gate["status"] for gate in case["gates"] if gate["key"] == "project_integrity")

        def export_state():
            return {p.relative_to(root).as_posix(): p.read_bytes()
                    for directory in (root / "exports", root / "evidence" / "verification-bundles")
                    for p in directory.rglob("*") if p.is_file()}

        assert client.get(integrity_endpoint).json()["status"] == "PASS"
        prior = client.post("/api/projects/evidence/assurance-cases", json=request)
        assert prior.status_code == 201 and integrity_gate(prior.json()) == "PASS"
        clean = client.post(endpoint, json=request)
        assert clean.status_code == 201, clean.text
        previous = export_state()
        assert previous
        if fault == "model_receipt":
            digest = run["model_artifact_sha256"]
            path = root / "objects" / "artifacts" / f"{digest}.json"
        else:
            digest = run["preprocessing_artifact_sha256"]
            path = root / "artifacts" / "sha256" / digest[:2] / digest
        original = path.read_bytes()
        store = ArtifactStore(root)
        ref = ArtifactRef(sha256=digest)
        assert store.verify(ref).valid
        try:
            if fault == "model_receipt":
                receipt = json.loads(original)
                receipt["size_bytes"] += 1
                path.write_text(json.dumps(receipt), encoding="utf-8")
            else:
                path.unlink()
            store.rebuild_index()
            assert not store.verify(ref).valid
            report = client.get(integrity_endpoint).json()
            assert report["status"] == "FAIL"
            assert any(issue["code"] == issue_code and issue["status"] == "FAIL" for issue in report["issues"])
            rejected = client.post(endpoint, json=request)
            assert rejected.status_code == 422, rejected.text
            assert "current project integrity is FAIL" in rejected.json()["detail"]
            assert export_state() == previous
            # The actual asynchronous route uses the same export service.
            started = client.post("/api/projects/evidence/verification-bundle-jobs", json=request)
            assert started.status_code == 202, started.text
            job = started.json()
            for _ in range(100):
                job = client.get(f"/api/projects/{session_id}/evidence/explanation-jobs/{job['job_id']}").json()
                if job["status"] not in {"queued", "running"}:
                    break
                time.sleep(0.02)
            assert job["status"] == "failed", job
            assert "current project integrity is FAIL" in job["error"]
            assert not job.get("output") and export_state() == previous
            fresh = client.post("/api/projects/evidence/assurance-cases", json=request)
            assert fresh.status_code == 201 and integrity_gate(fresh.json()) == "FAIL"
            assert client.post(endpoint, json=request).status_code == 422
            assert export_state() == previous
            # Previously written immutable declarative archives remain historical.
            historical = client.get(f"/api/projects/{session_id}/evidence/verification-bundles/{clean.json()['bundle_id']}/download")
            assert historical.status_code == 200 and historical.content == Path(clean.json()["path"]).read_bytes()
        finally:
            path.write_bytes(original)
            store.rebuild_index()
        assert store.verify(ref).valid
        assert client.get(integrity_endpoint).json()["status"] == "PASS"
        rebuilt = client.post("/api/projects/evidence/assurance-cases", json=request)
        assert rebuilt.status_code == 201 and integrity_gate(rebuilt.json()) == "PASS"
        recovered = client.post(endpoint, json=request)
        assert recovered.status_code == 201, recovered.text
        assert recovered.json()["bundle_id"] != clean.json()["bundle_id"]
        assert client.post("/api/projects/close", json=request).status_code == 204
