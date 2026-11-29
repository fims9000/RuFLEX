from math import inf, nextafter

from fastapi.testclient import TestClient

from ruflex.api.main import app


def test_strict_expert_rules_survive_fine_tuning_and_project_reopen(tmp_path):
    client = TestClient(app)
    path = str(tmp_path / "strict-expert-demo")
    project = client.post("/api/projects", json={"path": path, "name": "Strict expert demo"})
    assert project.status_code == 201, project.text
    session = project.json()["session_id"]
    csv = "x,z,target\n" + "".join(
        f"{index / 40},{index % 5},{index / 80}\n" for index in range(40)
    )
    dataset = client.post("/api/projects/dataset/confirm", json={
        "session_id": session, "csv_text": csv, "target": "target", "task": "regression",
    })
    assert dataset.status_code == 200, dataset.text
    trained = client.post("/api/projects/training/run", json={
        "session_id": session, "model_kind": "flat_neuro_fuzzy", "max_epochs": 2, "seed": 42,
    })
    assert trained.status_code == 201, trained.text
    run = trained.json()
    url = f"/api/projects/{session}/training/{run['run_id']}/expert-rules"

    def created(endpoint, payload):
        response = client.post(endpoint, json=payload)
        assert response.status_code == 201, response.text
        return response.json()

    def predict(x, revision=None):
        return created(f"{url}/predict", {"revision_id": revision, "inputs": {"x": x, "z": 2}})

    assert client.get(url).json() == {"revisions": [], "predictions": []}
    baseline = predict(0.8)
    lower = {"feature": "x", "operator": ">", "threshold": 0.7, "bound": "lower", "value": 1.0}
    upper = {**lower, "operator": "<=", "bound": "upper", "value": 0.9}

    overlapping = {**upper, "operator": ">="}
    for bad_rule in (overlapping, {**overlapping, "feature": "z"}):
        conflict = client.post(url, json={"rules": [lower, bad_rule]})
        assert conflict.status_code == 422
        assert "Conflicting expert rules" in conflict.text
    invalid = client.post(url, json={"rules": [{**lower, "feature": "absent"}]})
    assert invalid.status_code == 422
    assert "Unknown model feature" in invalid.text
    assert client.get(url).json()["revisions"] == []

    revision = created(url, {"rules": [lower, upper]})
    revision_id = revision["revision_id"]
    assert revision["source_model_sha256"] == run["model_artifact_sha256"]
    assert revision["model_sha256"] == run["model_artifact_sha256"]
    lower_id, upper_id = (rule["rule_id"] for rule in revision["rules"])
    boundary = predict(0.7, revision_id)
    assert boundary["matched_rule_ids"] == [upper_id]
    assert boundary["final_prediction"] <= 0.9
    adjacent = predict(nextafter(0.7, inf), revision_id)
    assert adjacent["matched_rule_ids"] == [lower_id]
    assert adjacent["final_prediction"] >= 1.0
    corrected = predict(0.8, revision_id)
    assert corrected["base_prediction"] == baseline["base_prediction"]
    assert corrected["final_prediction"] == max(corrected["base_prediction"], 1.0)

    tuned = created(f"{url}/fine-tune", {"revision_id": revision_id, "epochs": 2})
    tuned_id = tuned["revision_id"]
    assert tuned["parent_revision_id"] == revision_id
    assert tuned["model_sha256"] != revision["model_sha256"]
    assert tuned["preprocessing_sha256"] == revision["preprocessing_sha256"]
    assert tuned["split_identity"] == revision["split_identity"]
    assert tuned["rules"] == revision["rules"]
    after = predict(0.8, tuned_id)
    assert after["model_sha256"] == tuned["model_sha256"]
    assert after["base_prediction"] != corrected["base_prediction"]
    assert after["final_prediction"] == max(after["base_prediction"], 1.0)
    assert after["matched_rule_ids"] == [lower_id]

    assert client.post("/api/projects/close", json={"session_id": session}).status_code == 204
    reopened = client.post("/api/projects/open", json={"path": path, "read_only": False})
    assert reopened.status_code == 200, reopened.text
    url = url.replace(session, reopened.json()["session_id"])
    saved = client.get(url).json()
    assert saved["revisions"] == [tuned, revision]
    assert saved["predictions"] == [after, corrected, adjacent, boundary, baseline]
    replay = predict(0.8, tuned_id)
    assert replay["base_prediction"] == after["base_prediction"]
    assert replay["final_prediction"] == after["final_prediction"]
    assert replay["matched_rule_ids"] == after["matched_rule_ids"]

    edited_rule = {**tuned["rules"][0], "threshold": 0.75, "value": 1.2}
    edited = created(url, {"rules": [edited_rule, tuned["rules"][1]], "parent_revision_id": tuned_id})
    assert edited["parent_revision_id"] == tuned_id
    assert edited["model_sha256"] == tuned["model_sha256"]
    assert predict(0.73, edited["revision_id"])["matched_rule_ids"] == []
    assert predict(0.73, tuned_id)["matched_rule_ids"] == [lower_id]
    assert predict(0.8, edited["revision_id"])["final_prediction"] == 1.2

    # Matrix inference uses the same explicit revision and preserves raw
    # binary64 threshold semantics, without saving one trace per batch row.
    from pathlib import Path
    from uuid import UUID
    import pytest
    from ruflex.application.strict_expert_rules import predict_expert_matrix
    from ruflex.application.project_integrity import inspect_project_integrity

    root = Path(path)
    rows = [{"z": 2., "x": value} for value in (0.7, nextafter(0.7, inf), 0.8)]
    matrix = predict_expert_matrix(root, UUID(run['run_id']), UUID(tuned_id), rows)
    assert matrix.matched_rule_ids == ((UUID(upper_id),), (UUID(lower_id),), (UUID(lower_id),))
    for index, row in enumerate(rows):
        single = predict(row['x'], tuned_id)
        assert matrix.base_predictions[index] == pytest.approx(single['base_prediction'], abs=1e-6)
        assert matrix.final_predictions[index] == pytest.approx(single['final_prediction'], abs=1e-6)
    with pytest.raises(ValueError, match='at least one'):
        predict_expert_matrix(root, UUID(run['run_id']), None, [])
    with pytest.raises(ValueError, match='Row 2'):
        predict_expert_matrix(root, UUID(run['run_id']), None, [rows[0], {'x': .8}])
    assert not any(issue.code == 'STRICT_EXPERT_EVIDENCE_INVALID'
                   for issue in inspect_project_integrity(root).issues)
    revision_path = root / 'analyses' / 'strict-expert-rules' / run['run_id'] / 'revisions' / f'{tuned_id}.json'
    original = revision_path.read_text(encoding='utf-8')
    revision_path.write_text(original.replace(tuned['model_sha256'], '0' * 64), encoding='utf-8')
    history = client.get(url)
    assert history.status_code == 422
    assert any(issue.code == 'STRICT_EXPERT_EVIDENCE_INVALID'
               for issue in inspect_project_integrity(root).issues)
    revision_path.write_text(original, encoding='utf-8')
