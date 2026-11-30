from __future__ import annotations

import os
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from ruflex._paths import display_path, filesystem_path
from ruflex.api.main import app
from ruflex.application.artifacts import ArtifactIntegrityError, ArtifactMetadata, ArtifactStore
from ruflex.application.projects import ProjectService, ProjectValidationError
from ruflex.application.execution import LocalExecutor


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows extended-length filesystem regression")


def test_executor_deduplicates_ordinary_and_extended_project_paths(tmp_path: Path) -> None:
    executor = LocalExecutor()
    job_id = uuid4()
    release = Event()
    finished = Event()

    def operation():
        try:
            release.wait(timeout=5)
        finally:
            finished.set()

    try:
        assert executor.submit(project_root=tmp_path, job_id=job_id, operation=operation)
        assert executor.is_active(project_root=filesystem_path(tmp_path), job_id=job_id)
        assert not executor.submit(project_root=filesystem_path(tmp_path), job_id=job_id, operation=operation)
        assert not executor.resume(project_root=tmp_path, job_id=job_id, operation=operation)
        assert executor.cancel(project_root=filesystem_path(tmp_path), job_id=job_id)
    finally:
        release.set()
        assert finished.wait(timeout=5)


def long_root(base: Path) -> Path:
    root = base
    while len(str(root)) < 285:
        root /= "длинная папка проекта " + "x" * 24
    return root / "демонстрация"


def test_long_project_and_artifact_store_reopen_without_display_prefix(tmp_path: Path) -> None:
    root = long_root(tmp_path)
    created = ProjectService().create(root, name="Long project")
    assert created.summary().root == root
    assert not str(created.summary().root).startswith("\\\\?\\")
    store = ArtifactStore(root)
    reference = store.ingest_bytes(b"long project evidence", metadata=ArtifactMetadata(media_type="text/plain", source_kind="generated"))
    assert store.verify(reference).valid
    assert store.rebuild_index().artifact_count == 1
    with store.open(reference) as handle:
        assert handle.read() == b"long project evidence"
    destination = root / "reports" / "absolute-copy.txt"
    assert store.materialize(reference, destination).read_bytes() == b"long project evidence"
    with pytest.raises(ArtifactIntegrityError, match="escapes"):
        store.materialize(reference, root.parent / "outside.txt")
    reopened = ProjectService().open(root, read_only=True)
    assert reopened.id == created.id
    assert reopened.summary().root == root


def test_windows_prefix_roundtrip_and_workspace_boundaries(tmp_path: Path) -> None:
    assert display_path(filesystem_path(tmp_path)) == tmp_path
    assert filesystem_path(filesystem_path(tmp_path)) == filesystem_path(tmp_path)
    assert str(filesystem_path(Path(r"\\server\share\project"))) == r"\\?\UNC\server\share\project"
    assert str(display_path(Path(r"\\?\UNC\server\share\project"))) == r"\\server\share\project"
    service = ProjectService(workspace_root=filesystem_path(tmp_path / "workspace"))
    with pytest.raises(ProjectValidationError, match="escapes"):
        service.create(filesystem_path(tmp_path / "outside"), name="Outside")
    with pytest.raises(ProjectValidationError, match="traversal"):
        service.create(Path(str(filesystem_path(tmp_path)) + "\\..\\outside"), name="Traversal")


def test_studio_api_trains_and_reopens_a_long_project(tmp_path: Path) -> None:
    root = long_root(tmp_path)
    client = TestClient(app)
    created = client.post("/api/projects", json={"path": str(root), "name": "Long Studio project"})
    assert created.status_code == 201, created.text
    assert created.json()["root"] == str(root)
    session = created.json()["session_id"]
    csv = "entity_id,temperature,torque,target\n" + "\n".join(
        f"{index},{index % 17},{index % 13},{index % 2}" for index in range(96)
    )
    confirmed = client.post("/api/projects/dataset/confirm", json={
        "session_id": session, "csv_text": csv, "target": "target",
        "task": "binary_classification", "id_columns": ["entity_id"],
    })
    assert confirmed.status_code == 200, confirmed.text
    trained = client.post("/api/projects/training/run", json={"session_id": session, "model_kind": "decision_tree", "seed": 7})
    assert trained.status_code == 201, trained.text
    run = trained.json()["run_id"]
    evaluation = client.post("/api/projects/analyses/evaluations", json={"session_id": session, "run_id": run})
    assert evaluation.status_code == 201, evaluation.text
    assert client.post("/api/projects/close", json={"session_id": session}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": str(root)})
    assert reopened.status_code == 200, reopened.text
    session = reopened.json()["session_id"]
    assert client.get(f"/api/projects/{session}/training/latest").json()["run_id"] == run
    assert client.get(f"/api/projects/{session}/integrity").json()["status"] == "PASS"
    assert client.post("/api/projects/close", json={"session_id": session}).status_code == 204


def test_training_atomic_write_survives_a_brief_windows_reader(tmp_path: Path, monkeypatch) -> None:
    from ruflex import _paths
    from ruflex.application.training import _atomic_write_text

    destination = tmp_path / "job.json"
    destination.write_text('"QUEUED"', encoding="utf-8")
    original_replace = os.replace
    attempts = []

    def replace(source, target):
        attempts.append(str(target))
        if len(attempts) <= 2:
            assert destination.read_text(encoding="utf-8") == '"QUEUED"'
            raise PermissionError(13, "simulated open status reader", str(target), 32)
        original_replace(source, target)

    monkeypatch.setattr(_paths.os, "replace", replace)
    _atomic_write_text(destination, '"RUNNING"')
    assert destination.read_text(encoding="utf-8") == '"RUNNING"'
    assert len(attempts) == 3
    assert not list(tmp_path.glob(".training-*"))


def test_training_atomic_write_preserves_old_status_when_access_stays_denied(tmp_path: Path, monkeypatch) -> None:
    from ruflex import _paths
    from ruflex.application.training import _atomic_write_text

    destination = tmp_path / "job.json"
    destination.write_text('"QUEUED"', encoding="utf-8")
    attempts = []

    def denied(source, target):
        attempts.append(str(target))
        raise PermissionError(13, "simulated persistent access denial", str(target), 5)

    monkeypatch.setattr(_paths.os, "replace", denied)
    with pytest.raises(PermissionError):
        _atomic_write_text(destination, '"RUNNING"')
    assert len(attempts) == 6
    assert destination.read_text(encoding="utf-8") == '"QUEUED"'
    assert not list(tmp_path.glob(".training-*"))


def test_permission_error_without_winerror_is_preserved(tmp_path: Path, monkeypatch) -> None:
    from ruflex import _paths

    expected = PermissionError("Access denied without a Windows error code")

    def denied(source, target):
        raise expected

    monkeypatch.setattr(_paths.os, "replace", denied)
    with pytest.raises(PermissionError) as caught:
        _paths.replace_file(tmp_path / "source", tmp_path / "target")
    assert caught.value is expected
