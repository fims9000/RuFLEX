from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
import pandas as pd

from ruflex.api.main import app
from ruflex.application import runtime_training
from ruflex.application.datasets import build_dataset_contract, inspect_dataset, persist_dataset_bytes, persist_dataset_contract, run_data_audit
from ruflex.application.projects import ProjectService
from ruflex.application.training import train_model
from ruflex.runtime.errors import RuntimeIncompatibleError
from ruflex.runtime.registry import builtin_runtime_registry


def _confirmed_project(root) -> None:
    ProjectService().create(root, name="Runtime error identity")
    frame = pd.DataFrame({"x": range(36), "target": [index % 2 for index in range(36)]})
    source = persist_dataset_bytes(root, frame.to_csv(index=False).encode())
    profile = inspect_dataset(frame, source_artifact_sha256=source.sha256)
    contract = build_dataset_contract(profile, target="target", task="binary_classification")
    persist_dataset_contract(root, contract, run_data_audit(contract, frame), profile)


def test_train_model_preserves_typed_runtime_incompatibility(monkeypatch, tmp_path) -> None:
    root = tmp_path / "project"
    _confirmed_project(root)
    expected = RuntimeIncompatibleError("The frozen split is incompatible with this training request.")

    def reject(*args, **kwargs):
        raise expected

    monkeypatch.setattr(runtime_training, "train_with_adapter", reject)

    with pytest.raises(RuntimeIncompatibleError) as captured:
        train_model(root, model_kind="logistic_regression", seed=5)

    assert captured.value.code == "RUNTIME_INCOMPATIBLE"
    assert str(captured.value) == str(expected)


@pytest.mark.parametrize("failure", [ValueError("Estimator input is invalid"), OSError("Artifact storage failed")])
def test_train_model_preserves_actual_failure_category(monkeypatch, tmp_path, failure) -> None:
    root = tmp_path / "project"
    _confirmed_project(root)
    def reject(*args, **kwargs):
        raise failure

    monkeypatch.setattr(runtime_training, "train_with_adapter", reject)
    expected_type = OSError if isinstance(failure, OSError) else RuntimeError
    with pytest.raises(expected_type, match=str(failure)) as captured:
        train_model(root, model_kind="decision_tree", seed=42)
    assert "unavailable model adapter" not in str(captured.value)

def test_prepare_rejects_unsupported_task_before_reading_frame(monkeypatch) -> None:
    adapter = builtin_runtime_registry().resolve_model_adapter("native_flat_neuro_fuzzy")
    monkeypatch.setattr(runtime_training, "load_dataset_contract",
                        lambda root: SimpleNamespace(task="multiclass_classification"))

    def unexpected_frame_read(*args, **kwargs):
        pytest.fail("Incompatible training reached frame loading")

    monkeypatch.setattr(runtime_training, "load_dataset_frame", unexpected_frame_read)
    with pytest.raises(RuntimeIncompatibleError) as captured:
        runtime_training.prepare_training_inputs(
            Path("."), adapter, "flat_neuro_fuzzy", None, 42, 19, .2, .2, {}, None,
        )
    assert captured.value.code == "RUNTIME_INCOMPATIBLE"
    assert str(captured.value) == (
        "Adapter 'native_flat_neuro_fuzzy' cannot train model kind 'flat_neuro_fuzzy' "
        "for task 'multiclass_classification'."
    )


def test_public_training_rejects_unsupported_model_task_pair(tmp_path) -> None:
    root = tmp_path / "project"
    _confirmed_project(root)
    with TestClient(app) as client:
        opened = client.post("/api/projects/open", json={"path": str(root)})
        assert opened.status_code == 200, opened.text
        session_id = opened.json()["session_id"]
        try:
            result = client.post("/api/projects/training/run", json={
                "session_id": session_id, "model_kind": "linear_regression",
            })
            assert result.status_code == 422, result.text
            assert result.json() == {
                "code": "RUNTIME_INCOMPATIBLE",
                "detail": {
                    "code": "RUNTIME_INCOMPATIBLE",
                    "message": "Adapter 'native_linear' cannot train model kind 'linear_regression' for task 'binary_classification'.",
                },
            }
            history = client.get(f"/api/projects/{session_id}/training/runs")
            assert history.status_code == 200, history.text
            assert history.json() == []
        finally:
            client.post("/api/projects/close", json={"session_id": session_id})
