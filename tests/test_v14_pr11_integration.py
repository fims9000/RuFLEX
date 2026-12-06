"""Exercise the shared real API and explicit membership boundary."""
from uuid import UUID

from ruflex.application.training import load_training_run
from test_expert_root_continuation import checked, original


def test_gaussian_expert_and_sigmoid_inspection_coexist(original):
    client, root, sid, gaussian, expert_url = original
    assert client.get(expert_url).status_code == 200
    sigmoid = checked(client.post('/api/projects/training/run', json={
        'session_id': sid, 'model_kind': 'flat_neuro_fuzzy',
        'max_epochs': 2, 'seed': 42, 'membership_kind': 'sigmoid'}))
    assert sigmoid['model_spec']['membership_kind'] == 'sigmoid'
    run_url = f"/api/projects/{sid}/training/runs/{sigmoid['run_id']}"
    assert checked(client.get(run_url+'/fnf'), 200)['membership_kind'] == 'sigmoid'
    response = client.get(f"/api/projects/{sid}/training/{sigmoid['run_id']}/expert-rules")
    assert response.status_code == 200 and response.json() == {'revisions': [], 'predictions': []}
    edit = client.post(f"/api/projects/{sid}/training/{sigmoid['run_id']}/expert-rules/native-parameters/spec",
                       json={'revision_id': None})
    catalog = checked(edit, 200)
    assert catalog['binding']['parent_model_sha256'] == sigmoid['model_artifact_sha256']
    assert any(tensor['key'].endswith('.slopes') for tensor in catalog['tensors'])
    assert not any(tensor['key'].endswith('.raw_spreads') for tensor in catalog['tensors'])
    assert load_training_run(root, UUID(gaussian['run_id'])).model_artifact_sha256 == gaussian['model_artifact_sha256']
    assert client.get(expert_url).status_code == 200
    assert checked(client.get(f'/api/projects/{sid}/integrity'), 200)['status'] == 'PASS'
