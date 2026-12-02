"""Regression: a request-owned surface preview must not block saved FIS inference."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient
from ruflex.api import main as api
from ruflex.application.artifacts import ArtifactStore
from ruflex.domain.fis import AntecedentClause, FISSpec, FuzzyRule, FuzzyVariable, MembershipFunction, SugenoConsequent


def spec_for(kind):
    temperature = FuzzyVariable(name='temperature', minimum=0, maximum=40, terms=[MembershipFunction(name='warm', kind='gaussian', parameters=(20, 5))])
    torque = FuzzyVariable(name='torque', minimum=0, maximum=100, terms=[MembershipFunction(name='mid', kind='gaussian', parameters=(50, 12))])
    output = FuzzyVariable(name='risk', minimum=0, maximum=10, role='output', terms=[MembershipFunction(name='mid', parameters=(0, 5, 10))])
    rule = FuzzyRule(name='r', clauses=[AntecedentClause(variable='temperature', term='warm'), AntecedentClause(variable='torque', term='mid')], output_term='mid', sugeno_consequent=SugenoConsequent(kind='constant', constant=7) if kind == 'sugeno' else None)
    return FISSpec(name='surface race', system_type=kind, inputs=[temperature, torque], output=output, rules=[rule])


@pytest.mark.parametrize('kind', ['sugeno', 'mamdani'])
@pytest.mark.parametrize('first', ['surface', 'evaluate'])
def test_request_owned_preview_does_not_block_persisted_trace(tmp_path, monkeypatch, kind, first):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA', '1')
    client = TestClient(api.app)
    root = tmp_path / 'project'
    response = client.post('/api/projects', json={'path': str(root), 'name': 'Guard regression'})
    assert response.status_code == 201, response.text
    sid = response.json()['session_id']
    spec = spec_for(kind)
    initial = client.post('/api/projects/fis/save', json={'session_id': sid, 'spec': spec.model_dump(mode='json')})
    assert initial.status_code == 200, initial.text
    # A draft preview is intentionally for a different revision from the saved model.
    draft = spec.model_copy(update={'rules': [spec.rules[0].model_copy(update={'weight': .8})]})
    surface_body = {'session_id': sid, 'spec': draft.model_dump(mode='json'), 'x_variable': 'temperature', 'y_variable': 'torque', 'fixed_inputs': {}, 'resolution': 3}
    inputs = {'temperature': 20, 'torque': 50}
    run_body = {'session_id': sid, 'inputs': inputs, 'persist_trace': True}
    entered, release = Event(), Event()
    original = api.evaluate_response_surface if first == 'surface' else api.evaluate_fis

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(15), 'test barrier timed out'
        return original(*args, **kwargs)

    monkeypatch.setattr(api, 'evaluate_response_surface' if first == 'surface' else 'evaluate_fis', delayed)
    prefix = '/api/projects/fis/'
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(client.post, prefix + ('response-surface' if first == 'surface' else 'evaluate'), json=surface_body if first == 'surface' else run_body)
        try:
            assert entered.wait(10), 'delayed handler did not enter'
            if first == 'surface':
                # Save may complete while the isolated draft preview remains active.
                saved = client.post(prefix + 'save', json={'session_id': sid, 'spec': draft.model_dump(mode='json')})
                assert saved.status_code == 200, saved.text
                second = client.post(prefix + 'evaluate', json=run_body)
            else:
                # A real write still cannot race the persisted inference.
                refused = client.post('/api/projects/metadata', json={'session_id': sid, 'description': 'must not write'})
                assert refused.status_code == 409 and refused.json()['code'] == 'PROJECT_BUSY', refused.text
                saved = initial
                second = client.post(prefix + 'response-surface', json=surface_body)
        finally:
            release.set()
        one = future.result(timeout=20)
    assert one.status_code == 200, one.text
    assert second.status_code == 200, second.text
    run = (second if first == 'surface' else one).json()
    preview = (one if first == 'surface' else second).json()
    assert preview['semantic_hash'] != initial.json()['semantic_hash']
    if first == 'surface':
        assert preview['semantic_hash'] == saved.json()['semantic_hash']
    else:
        assert preview['semantic_hash'] != saved.json()['semantic_hash']
    result = run['evaluation']
    assert result['output_name'] == 'risk'
    assert result['output'] == pytest.approx(7 if kind == 'sugeno' else 5, abs=1e-5)
    assert result['trace']['input_values'] == inputs
    assert result['trace']['semantic_hash'] == saved.json()['semantic_hash']
    trace_records = [r for r in ArtifactStore(root).list_records() if r.media_type == 'application/vnd.ruflex.fis-trace+json']
    assert len(trace_records) == 1 and trace_records[0].sha256 == run['trace_artifact_sha256']
    assert client.post('/api/projects/close', json={'session_id': sid}).status_code == 204
    reopened = client.post('/api/projects/open', json={'path': str(root), 'read_only': True})
    assert reopened.status_code == 200, reopened.text
    ro = reopened.json()['session_id']
    latest = client.get(f'/api/projects/{ro}/fis/trace/latest')
    assert latest.status_code == 200 and latest.json() == result, latest.text
    # Read-only preview/evaluation are allowed; persistence is forbidden.
    assert client.post(prefix + 'response-surface', json={**surface_body, 'session_id': ro}).status_code == 200
    readonly = client.post(prefix + 'evaluate', json={**run_body, 'session_id': ro, 'persist_trace': False})
    assert readonly.status_code == 200 and readonly.json()['trace_artifact_sha256'] is None, readonly.text
    assert client.post(prefix + 'evaluate', json={**run_body, 'session_id': ro}).status_code == 403
    assert len([r for r in ArtifactStore(root).list_records() if r.media_type == 'application/vnd.ruflex.fis-trace+json']) == 1
    exported = client.get(f'/api/projects/{ro}/fis/export/matlab')
    if kind == 'sugeno':
        # The established interoperability boundary is exact Type-1 Mamdani
        # export only. Do not broaden it to make the regression test pass.
        assert exported.status_code == 422 and 'Sugeno export is blocked' in exported.text
        canonical = client.get(f'/api/projects/{ro}/fis/canonical.json')
        assert canonical.status_code == 200, canonical.text
        assert FISSpec.model_validate_json(canonical.text).semantic_hash == saved.json()['semantic_hash']
        return
    assert exported.status_code == 200, exported.text
    dest = client.post('/api/projects', json={'path': str(tmp_path / 'imported'), 'name': 'Roundtrip'})
    assert dest.status_code == 201, dest.text
    imported_sid = dest.json()['session_id']
    imported = client.post(prefix + 'import/matlab', json={'session_id': imported_sid, 'source': exported.text})
    assert imported.status_code == 200 and imported.json()['spec'] is not None, imported.text
    roundtrip = client.post(prefix + 'evaluate', json={'session_id': imported_sid, 'inputs': inputs, 'persist_trace': False})
    assert roundtrip.status_code == 200, roundtrip.text
    assert roundtrip.json()['evaluation']['output_name'] == 'risk'
    assert roundtrip.json()['evaluation']['output'] == pytest.approx(result['output'], abs=1e-5)
