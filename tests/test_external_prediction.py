"""TECH-PARITY-RESTORE-02A: real fits on disposable data, frozen external replay."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ruflex.api.main import app
from ruflex.application.artifacts import ArtifactRef, ArtifactStore
from ruflex.application.datasets import create_split_contract
from ruflex.application.model_runtime import predict_persisted_run
from ruflex.application.training import train_model
from ruflex.data.datasets import TabularDataset
from ruflex.runtime import builtin_runtime_registry


def create_model(tmp_path, *, kind="linear_regression", task="regression", mode="minmax", categorical=False, explicit=False, membership_kind="gaussian"):
    root = tmp_path / "project"
    client = TestClient(app)
    session = client.post("/api/projects", json={"path":str(root), "name":"External prediction test"}).json()["session_id"]
    x = np.arange(48, dtype=float)
    y = 2*x + 3 if task == "regression" else (x % 2).astype(int)
    frame = pd.DataFrame({"x":x, "z":(x*7)%19+0.25, "target":y})
    if categorical:
        frame["z"] = pd.Series(["a", "b", "c"] * 16, dtype="object")
        frame.loc[[3,8], "x"] = np.nan
        frame.loc[5,"z"] = None
    source = frame.to_csv(index=False)
    response = client.post("/api/projects/dataset/confirm", json={"session_id":session, "csv_text":source,
        "target":"target", "task":task, "id_columns":[]})
    assert response.status_code == 200, response.text
    split = create_split_contract(root, family="RANDOM", split_seed=31) if explicit else None
    run = train_model(root, model_kind=kind, seed=31, split_contract_id=str(split.split_id) if split else None,
        normalization=mode, max_epochs=2, max_rules=3, n_estimators=3, max_depth=2, hidden_units=4,
        batch_size=16, patience=2, hidden_stages=1, group_size=2, concepts_per_block=1, learning_rate=.03,
        **({"membership_kind":membership_kind} if kind == "flat_neuro_fuzzy" else {}))
    return client, root, session, run, source


def call(client, session, run, raw, *, filename="new.csv", **extra):
    return client.post("/api/projects/external-predictions", json={"session_id":session, "run_id":str(run.run_id),
        "filename":filename, "content_base64":base64.b64encode(raw).decode(), "external_data_confirmed":True, **extra})


def original_state(root):
    # All canonical files except the artifact store (new external objects are added there).
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and p.relative_to(root).parts[0] != "artifacts"
            and p.relative_to(root).parts[:2] != ("objects","artifacts")}


def independent_matrix(root, run, values):
    with ArtifactStore(root).open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as stream:
        frozen = json.load(stream)
    normalization = frozen["normalization"]
    matrix = np.array(values, dtype=float)
    if normalization["mode"] == "minmax":
        scale = np.array(normalization["maximum"])-np.array(normalization["minimum"])
        return (matrix-normalization["minimum"])/np.where(scale == 0,1,scale)
    if normalization["mode"] == "standard":
        scale = np.array(normalization["scale"])
        return (matrix-normalization["center"])/np.where(scale==0,1,scale)
    return matrix


def prevent_fit_and_original_read(monkeypatch, run):
    def forbidden(*args, **kwargs): pytest.fail("External route attempted fit, new split or original dataset access")
    monkeypatch.setattr(TabularDataset, "split", forbidden)
    from ruflex.application import datasets, training, runtime_training
    monkeypatch.setattr(datasets, "load_dataset_frame", forbidden)
    monkeypatch.setattr(runtime_training, "load_dataset_frame", forbidden)
    monkeypatch.setattr(runtime_training, "train_with_adapter", forbidden)
    monkeypatch.setattr(training, "train_model", forbidden)
    from ruflex.runtime.builtins import _BuiltinAdapter
    monkeypatch.setattr(_BuiltinAdapter, "fit", forbidden)
    original = ArtifactStore.open
    original_verify = ArtifactStore.verify
    def guarded(self, ref):
        assert ref.sha256 != run.dataset_artifact_sha256, "original data artifact opened"
        return original(self, ref)
    def guarded_verify(self, ref):
        assert ref.sha256 != run.dataset_artifact_sha256, "original data blob read for hash verification"
        return original_verify(self, ref)
    monkeypatch.setattr(ArtifactStore, "open", guarded)
    monkeypatch.setattr(ArtifactStore, "verify", guarded_verify)


CASES = [
    ("linear_regression", "regression"), ("logistic_regression", "binary_classification"),
    *((kind, task) for kind in ("decision_tree", "random_forest", "gradient_boosting", "mlp", "flat_neuro_fuzzy")
      for task in ("regression", "binary_classification")),
    ("deep_fuzzy_feature_learning", "regression"),
]

@pytest.mark.parametrize("kind,task", CASES)
def test_every_native_compatible_family(tmp_path, monkeypatch, kind, task):
    client, root, session, run, _ = create_model(tmp_path, kind=kind, task=task, explicit=True)
    before = original_state(root)
    expected = predict_persisted_run(root, run, independent_matrix(root, run, [[49,4],[52,8],[55,13]]))
    prevent_fit_and_original_read(monkeypatch, run)
    no_labels = call(client, session, run, b"x,z\n49,4\n52,8\n55,13\n")
    assert no_labels.status_code == 201, no_labels.text
    result = no_labels.json()["result"]
    assert result["purpose"] == "EXTERNAL_PREDICTION" and result["row_count"] == 3
    assert result["run_id"] == str(run.run_id) and result["model_artifact_sha256"] == run.model_artifact_sha256
    assert result["preprocessing_artifact_sha256"] == run.preprocessing_artifact_sha256
    assert result["metrics"] == {} and result["labelled_count"] == 0
    np.testing.assert_allclose([r["prediction"] for r in result["rows"]], expected.prediction, rtol=1e-6, atol=1e-6)
    if task == "binary_classification":
        np.testing.assert_allclose([r["probability"] for r in result["rows"]], expected.probability, atol=1e-8)
        labelled = b"x,target,z\n49,0,4\n52,1,8\n55,1,13\n"
    else:
        labelled = b"x,target,z\n49,101,4\n52,107,8\n55,113,13\n"
    response = call(client, session, run, labelled)
    assert response.status_code == 201, response.text
    labelled_result = response.json()["result"]
    assert labelled_result["labelled_count"] == 3 and labelled_result["metrics"]
    np.testing.assert_allclose([r["prediction"] for r in labelled_result["rows"]], expected.prediction, rtol=1e-6, atol=1e-6)
    if task == "regression":
        expected_mae = np.mean(np.abs(np.asarray(expected.prediction)-np.array([101,107,113])))
        assert labelled_result["metrics"]["mae"] == pytest.approx(expected_mae)
    else:
        assert labelled_result["metrics"]["accuracy"] == pytest.approx(np.mean(np.array(expected.prediction)==[0,1,1]))
    assert before == original_state(root), "training/validation/TEST state mutated"
    print("EXTERNAL_FAMILY_JSON="+json.dumps({"kind":kind,"task":task,"run_id":str(run.run_id),"expected":expected.prediction,
        "actual":[r["prediction"] for r in result["rows"]],"metrics":labelled_result["metrics"],"original_state_unchanged":True,"fit_and_original_data_access_forbidden":True}))


@pytest.mark.parametrize("mode", ["standard", "minmax", "none"])
def test_categorical_imputation_and_xlsx(tmp_path, monkeypatch, mode):
    client, root, session, run, _ = create_model(tmp_path, mode=mode, categorical=True)
    with ArtifactStore(root).open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as stream:
        frozen = json.load(stream)
    enc = frozen["categorical_encoding"]["categories"]["z"]
    expected = predict_persisted_run(root, run, independent_matrix(root, run, [[49,enc["a"]], [frozen["imputation_values"]["x"],-1], [55,enc[frozen["imputation_values"]["z"]]]]))
    prevent_fit_and_original_read(monkeypatch, run)
    csv_response = call(client, session, run, b"x,z,target\n49,a,101\n,new_category,\n55,,113\n")
    assert csv_response.status_code == 201, csv_response.text
    result = csv_response.json()["result"]
    assert result["unknown_category_counts"] == {"z":1} and result["missing_feature_counts"] == {"x":1,"z":1}
    assert result["labelled_count"] == 2 and result["rows"][1]["truth"] is None
    np.testing.assert_allclose([r["prediction"] for r in result["rows"]], expected.prediction, rtol=1e-12, atol=1e-12)
    stream = io.BytesIO()
    pd.DataFrame({"x":[49,None,55],"z":["a","new_category",None],"target":[101,None,113]}).to_excel(stream,index=False)
    excel = call(client, session, run, stream.getvalue(), filename="new.xlsx")
    assert excel.status_code == 201, excel.text
    assert excel.json()["result"]["rows"] == result["rows"]


def test_schema_failure_atomicity_and_readonly(tmp_path):
    client, root, session, run, source = create_model(tmp_path)
    store = ArtifactStore(root)
    before = {record.sha256 for record in store.list_records()}
    bad_inputs = [(b"z,x\n1,2\n", "order"), (b"x\n1\n", "composition"),
                  (b"x,z,extra\n1,2,3\n", "composition"), (b"x,x\n1,2\n", "unique"),
                  (b"x,z\n1,2,3\n", "width"), (b"x,z\nno,2\n", "numeric"),
                  (b"x,z\ninf,2\n", "finite"), (b"x,z\ntrue,2\n", "booleans"),
                  (b"x,z,target\n1,2,no\n", "numeric"), (source.encode(), "known training dataset")]
    for raw, message in bad_inputs:
        response = call(client, session, run, raw)
        assert response.status_code == 422, response.text
        assert message.lower() in response.text.lower(), response.text
    excel = io.BytesIO()
    pd.DataFrame({"x":["49"],"z":[2]}).to_excel(excel,index=False)
    assert call(client, session, run, excel.getvalue(),filename="new.xlsx").status_code == 422
    assert call(client, session, run, b"x,z\n49,2\n",filename="model.pkl").status_code == 422
    assert call(client, session, run, b"x,z\n49,2\n",external_data_confirmed=False).status_code == 422
    assert call(client, session, run, b"x,z\n49,2\n",model_path="arbitrary.pkl").status_code == 422
    assert {record.sha256 for record in store.list_records()} == before
    ro = client.post("/api/projects/open",json={"path":str(root),"read_only":True}).json()["session_id"]
    assert call(client, ro, run, b"x,z\n49,2\n").status_code == 403
    assert {record.sha256 for record in store.list_records()} == before


def test_persistence_export_and_project_boundary(tmp_path):
    client, root, session, run, _ = create_model(tmp_path)
    before = original_state(root)
    raw = b"x,z,target\n49,3,101\n52,8,107\n"
    response = call(client, session, run, raw)
    assert response.status_code == 201, response.text
    receipt = response.json(); digest = receipt["artifact_sha256"]; saved = receipt["result"]
    assert saved["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert saved["metrics"]["mae"] < 1e-8
    store = ArtifactStore(root)
    assert store.verify(ArtifactRef(sha256=digest)).valid
    with store.open(ArtifactRef(sha256=saved["input_sha256"])) as handle:
        assert handle.read() == raw
    records = {record.sha256:record for record in store.list_records()}
    assert set(records[digest].parent_artifacts) == {saved["input_sha256"], run.model_artifact_sha256, run.preprocessing_artifact_sha256}
    assert before == original_state(root)
    client.post("/api/projects/close",json={"session_id":session})
    reopened = client.post("/api/projects/open",json={"path":str(root),"read_only":True}).json()["session_id"]
    history = client.get(f"/api/projects/{reopened}/external-predictions")
    assert history.status_code == 200 and history.json()[0]["artifact_sha256"] == digest
    assert client.get(f"/api/projects/{reopened}/external-predictions/{digest}").json() == receipt
    exported = client.get(f"/api/projects/{reopened}/external-predictions/{digest}/csv")
    assert exported.status_code == 200 and "attachment" in exported.headers["Content-Disposition"]
    records = list(csv.DictReader(io.StringIO(exported.text)))
    assert len(records) == 2 and all(row["result_artifact_sha256"]==digest and row["run_id"]==str(run.run_id) for row in records)
    other = client.post("/api/projects",json={"path":str(tmp_path/'other'),"name":"Other"}).json()["session_id"]
    assert call(client,other,run,raw).status_code == 422
    assert client.get(f"/api/projects/{other}/external-predictions/{digest}").status_code == 422
    # Corrupt persisted result: view and export fail closed, not recompute.
    store._blob(digest).write_bytes(b"{}")
    assert client.get(f"/api/projects/{reopened}/external-predictions/{digest}").status_code == 422
    assert client.get(f"/api/projects/{reopened}/external-predictions/{digest}/csv").status_code == 422
    print("PERSISTENCE_JSON="+json.dumps({"receipt":receipt,"export":exported.text,"reopened_readonly":True}))


@pytest.mark.parametrize("artifact", ["model_artifact_sha256", "preprocessing_artifact_sha256"])
def test_corrupt_model_or_preprocessor_rejected(tmp_path, artifact):
    client,root,session,run,_ = create_model(tmp_path)
    store=ArtifactStore(root)
    store._blob(getattr(run,artifact)).write_bytes(b"corrupt")
    response=call(client,session,run,b"x,z\n49,2\n")
    assert response.status_code==422, response.text
    assert client.get(f"/api/projects/{session}/external-predictions").json()==[]


def test_target_semantics_and_undefined_metrics(tmp_path):
    client,root,session,run,_ = create_model(tmp_path,kind="logistic_regression",task="binary_classification")
    assert call(client,session,run,b"x,z,target\n49,2,2\n").status_code==422
    result=call(client,session,run,b"x,z,target\n49,2,1\n").json()["result"]
    assert "accuracy" in result["metrics"] and "roc_auc" not in result["metrics"]


def test_flat_model_bundle_rejects_untrusted_pickle(tmp_path):
    # A valid torch archive can still contain a disallowed arbitrary global.
    import torch
    from ruanfis.serialization import load_model_bundle
    class Disallowed:
        def __reduce__(self): return (eval, ("1+1",))
    payload = tmp_path / "untrusted.pt"
    torch.save({"config":{},"state_dict":{},"metadata":Disallowed()},payload)
    with pytest.raises(Exception,match="[Ww]eights only|[Uu]nsupported global|[Ww]eightsUnpickler"):
        load_model_bundle(payload)


def test_external_rejects_damaged_split_metadata(tmp_path, monkeypatch):
    client, root, session, run, _ = create_model(tmp_path, explicit=True)
    path = root / 'data' / 'splits' / f'{run.split.split_contract_id}.json'
    payload = json.loads(path.read_text())
    payload['role_source_rows']['train'][0] = payload['role_source_rows']['test'][0]
    path.write_text(json.dumps(payload))
    prevent_fit_and_original_read(monkeypatch, run)
    response = call(client, session, run, b'x,z\n49,4\n')
    assert response.status_code == 422, response.text
    assert 'disjoint' in response.json()['detail']


def test_saved_external_forecast_rejects_mismatched_training_run(tmp_path, monkeypatch):
    """A hash-valid result cannot claim a different, existing TrainingRun."""
    from ruflex.application.artifacts import ArtifactMetadata
    from ruflex.application.external_prediction import MEDIA_TYPE

    client, root, session, run, _ = create_model(tmp_path)
    other = train_model(root, model_kind="decision_tree", seed=31, max_depth=2)
    receipt = call(client, session, run, b"x,z\n49,4\n").json()
    result = receipt["result"]
    result["run_id"] = str(other.run_id)
    store = ArtifactStore(root)
    forged = store.ingest_bytes(json.dumps(result).encode(), metadata=ArtifactMetadata(
        media_type=MEDIA_TYPE, source_kind="generated", parent_artifacts=[
            result["input_sha256"], result["model_artifact_sha256"], result["preprocessing_artifact_sha256"]]))
    prevent_fit_and_original_read(monkeypatch, run)
    reopened = client.post("/api/projects/open", json={"path":str(root), "read_only":True}).json()["session_id"]
    url = f"/api/projects/{reopened}/external-predictions"
    assert client.get(f"{url}/{receipt['artifact_sha256']}").status_code == 200
    for path in (f"{url}/{forged.sha256}", f"{url}/{forged.sha256}/csv", url):
        response = client.get(path)
        assert response.status_code == 422, response.text


@pytest.mark.parametrize("parent", ["input_sha256", "model_artifact_sha256", "preprocessing_artifact_sha256"])
def test_saved_external_forecast_rejects_corrupted_parent(tmp_path, monkeypatch, parent):
    client, root, session, run, _ = create_model(tmp_path)
    receipt = call(client, session, run, b"x,z\n49,4\n").json()
    store = ArtifactStore(root)
    store._blob(receipt["result"][parent]).write_bytes(b"corrupt")
    prevent_fit_and_original_read(monkeypatch, run)
    reopened = client.post("/api/projects/open", json={"path":str(root), "read_only":True}).json()["session_id"]
    url = f"/api/projects/{reopened}/external-predictions"
    for path in (f"{url}/{receipt['artifact_sha256']}", f"{url}/{receipt['artifact_sha256']}/csv", url):
        response = client.get(path)
        assert response.status_code == 422, response.text


@pytest.mark.parametrize("kind,membership", [
    ("flat_neuro_fuzzy", "gaussian"), ("flat_neuro_fuzzy", "sigmoid"),
    ("deep_fuzzy_feature_learning", "gaussian"),
])
def test_saved_external_forecast_reopens_after_dataset_change(tmp_path, monkeypatch, kind, membership):
    """Historical forecast uses its own frozen run, not the current dataset."""
    client, root, session, run, _ = create_model(tmp_path, kind=kind, explicit=True, membership_kind=membership)
    response = call(client, session, run, b"x,z\n49,4\n52,8\n")
    assert response.status_code == 201, response.text
    receipt = response.json()
    replacement = client.post("/api/projects/dataset/confirm", json={"session_id":session,
        "csv_text":"other,target\n1,2\n2,4\n3,6\n4,8\n5,10\n", "target":"target", "task":"regression", "id_columns":[]})
    assert replacement.status_code == 200, replacement.text
    before = {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in root.rglob("*") if p.is_file()}
    prevent_fit_and_original_read(monkeypatch, run)
    reopened = client.post("/api/projects/open", json={"path":str(root), "read_only":True}).json()["session_id"]
    url = f"/api/projects/{reopened}/external-predictions"
    digest = receipt["artifact_sha256"]
    assert client.get(f"{url}/{digest}").json() == receipt
    assert client.get(url).json()[0]["artifact_sha256"] == digest
    assert client.get(f"{url}/{digest}/csv").status_code == 200
    assert before == {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in root.rglob("*") if p.is_file()}


def test_saved_external_forecast_missing_run_and_transform_do_not_recreate_directories(tmp_path):
    client, root, session, run, _ = create_model(tmp_path)
    receipt = call(client, session, run, b"x,z\n49,4\n").json()
    reopened = client.post("/api/projects/open", json={"path":str(root), "read_only":True}).json()["session_id"]
    url = f"/api/projects/{reopened}/external-predictions/{receipt['artifact_sha256']}"
    for directory in (root / "data" / "transforms", root / "runs"):
        backup = directory.with_name(directory.name + "-backup")
        directory.rename(backup)
        try:
            assert client.get(url).status_code == 422
            assert not directory.exists()
        finally:
            backup.rename(directory)
