"""Exercise persisted Sigmoid and Deep continuation through the real product API."""
import io
import json
from uuid import UUID, uuid4

import numpy as np
import pytest
import torch

from ruanfis.serialization import load_model_bundle
from ruflex.application.artifacts import ArtifactMetadata, ArtifactStore
from ruflex.application.model_runtime import predict_persisted_run
from ruflex.application.strict_expert_rules import _source, original_numeric_split
from ruflex.application.training import _research_access_path
from ruflex.data.datasets import NormalizationArtifact
from test_expert_root_continuation import assert_same_state, checked, fit_trace, original, snapshot
from test_expert_fine_tune_config import CONFIG
from test_expert_workflow import wait_for_job


@pytest.fixture
def native(original, request):
    client, root, sid, _, _ = original
    if request.param == 'sigmoid':
        run = checked(client.post('/api/projects/training/run', json={
            'session_id': sid, 'model_kind': 'flat_neuro_fuzzy', 'membership_kind': 'sigmoid',
            'max_epochs': 2, 'seed': 42}))
    else:
        import time
        from ruflex.application.datasets import create_split_contract
        split = create_split_contract(root, family='RANDOM', split_seed=42)
        plan = {'name': 'Deep continuation synthetic', 'split_id': str(split.split_id), 'variants': [{
            'name': 'Deep', 'model_kind': 'deep_fuzzy_feature_learning', 'seeds': [42],
            'max_epochs': 2, 'group_size': 1, 'hidden_stages': 2, 'decision_input_mode': 'raw_and_all_stages'}]}
        experiment = checked(client.post('/api/projects/research/plans', json={'session_id': sid, 'plan': plan}))
        identifier = experiment['job_id']
        checked(client.post('/api/projects/research/start', json={'session_id': sid, 'experiment_id': identifier}), 202)
        research_url = f'/api/projects/{sid}/research/plans/{identifier}'
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            view = checked(client.get(research_url), 200)
            if not view['active'] and view['job']['status'] in {'succeeded', 'failed'}:
                break
            time.sleep(.05)
        assert view['job']['status'] == 'succeeded' and len(view['cells']) == 1, view
        run = checked(client.get(research_url + '/cells/' + view['cells'][0]['key']), 200)['run']
    return client, root, sid, run, f"/api/projects/{sid}/training/{run['run_id']}/expert-rules"


@pytest.mark.parametrize('native', ['sigmoid', 'deep'], indirect=True)
def test_exact_native_continuation_job_child_inference_and_reopen(native, monkeypatch):
    client, root, sid, run, url = native
    deep = run['model_kind'] == 'deep_fuzzy_feature_learning'
    frozen = _source(root, UUID(run['run_id']))
    split = original_numeric_split(root, frozen, frozen.split.split_identity)
    store = ArtifactStore(root)
    original_digest = run['model_artifact_sha256']
    original_bytes = store._blob(original_digest).read_bytes()
    root_state = torch.load(io.BytesIO(original_bytes), weights_only=True)['state_dict']
    calls = fit_trace(monkeypatch)
    request = {'revision_id': None, 'epochs': 2, 'config': CONFIG, 'request_id': str(uuid4())}
    checked(client.post(url + '/jobs', json=request))
    job = wait_for_job(client, url, request['request_id'])
    assert job['status'] == 'succeeded', job
    child = checked(client.get(url), 200)['revisions'][0]
    assert child['schema_version'] == 2 and child['rules'] == []
    assert child['revision_id'] == job['output']['revision_id']
    assert child['source_model_sha256'] == original_digest
    assert child['model_sha256'] != original_digest
    assert_same_state(calls[0][1], root_state)
    for actual, expected in zip(calls[0][2], (split.train_features, split.train_targets,
            split.validation_features, split.validation_targets), strict=True):
        assert torch.equal(actual, torch.as_tensor(expected, dtype=torch.float32))
    assert checked(client.post(url + '/jobs', json=request))['output'] == job['output']
    assert len(calls) == 1
    assert client.post(url + '/jobs', json={**request, 'epochs': 3}).status_code == 409
    # A bounds-only revision inherits the exact trained model. Fine-tune that
    # version and keep the bounds in the resulting separate checkpoint.
    bounded = checked(client.post(url, json={'parent_revision_id': child['revision_id'], 'rules': [
        {'feature': 'x', 'operator': '>', 'threshold': .5, 'bound': 'lower', 'value': 2.}]}))
    assert bounded['model_sha256'] == child['model_sha256']
    grandchild = checked(client.post(url + '/fine-tune', json={'revision_id': bounded['revision_id'],
        'epochs': 1, 'config': CONFIG, 'request_id': str(uuid4())}))
    assert grandchild['rules'] == bounded['rules'] and grandchild['parent_revision_id'] == bounded['revision_id']
    assert len(calls) == 2
    assert_same_state(calls[1][1], torch.load(store._blob(child['model_sha256']), weights_only=True)['state_dict'])
    bundle = load_model_bundle(store._blob(grandchild['model_sha256']), map_location='cpu')
    assert bundle.metadata['input_model_sha256'] == bounded['model_sha256']
    if deep:
        assert bundle.metadata['model_spec']['fit_binding'] == run['model_spec']['fit_binding']
        assert bundle.metadata['model_spec']['trained_config'] == bundle.config
        assert len(bundle.model.stages) == 2 and len(bundle.model.stages[0].blocks) == 2
    else:
        assert bundle.metadata['fit_binding'] == run['model_spec']['fit_binding']
    assert json.loads(store._record(grandchild['model_sha256']).read_bytes())['parent_artifacts'] == [
        bounded['model_sha256'], run['preprocessing_artifact_sha256']]
    inputs = {'x': .8, 'z': 1.}
    matrix = NormalizationArtifact.from_dict(run['normalization']).transform_array(np.array([[.8, 1.]]))
    raw = float(bundle.model(torch.as_tensor(matrix, dtype=torch.float32)).detach().reshape(-1)[0])
    payload = {'revision_id': grandchild['revision_id'], 'inputs': inputs}
    prediction = checked(client.post(url + '/predict', json=payload))
    assert prediction['base_prediction'] == pytest.approx(raw, abs=1e-6)
    assert prediction['final_prediction'] == max(raw, 2.)
    root_prediction = checked(client.post(url + '/inference', json={'revision_id': None, 'inputs': inputs}), 200)
    assert root_prediction['base_prediction'] == pytest.approx(predict_persisted_run(root, frozen, matrix).prediction[0])
    rules = checked(client.get(url + '/native-rules', params={'revision_id': grandchild['revision_id']}), 200)
    assert rules['model_sha256'] == grandchild['model_sha256']
    assert all(v['membership_kind'] == ('GaussianMembership' if deep else 'SigmoidMembership')
               for layer in rules['layers'] for v in layer['variables'])
    if deep:
        assert len(rules['layers']) == 4
    catalog = checked(client.post(url + '/native-parameters/spec', json={'revision_id': grandchild['revision_id']}), 200)
    assert catalog['binding']['parent_model_sha256'] == grandchild['model_sha256']
    assert any(t['key'].endswith('.raw_spreads' if deep else '.slopes') for t in catalog['tensors'])
    changes = checked(client.get(url + '/native-parameter-changes/' + grandchild['revision_id']), 200)
    assert changes['changes'] and changes['parent_model_sha256'] == bounded['model_sha256']
    validation = checked(client.post(url + '/validation', json={'revision_id': grandchild['revision_id']}))
    assert validation['split_identity'] == run['split']['split_identity']
    assert validation['model_sha256'] == grandchild['model_sha256']
    assert client.get(url + '/packages/' + grandchild['revision_id']).status_code == 200
    assert checked(client.get(f'/api/projects/{sid}/integrity'), 200)['status'] == 'PASS'
    assert not _research_access_path(root, frozen.dataset_fingerprint).exists()
    assert store._blob(original_digest).read_bytes() == original_bytes
    assert client.post('/api/projects/close', json={'session_id': sid}).status_code == 204
    reopened = checked(client.post('/api/projects/open', json={'path': str(root), 'read_only': True}), 200)
    readonly = url.replace(sid, reopened['session_id'])
    before = snapshot(root)
    assert len(checked(client.get(readonly), 200)['revisions']) == 3
    assert checked(client.post(readonly + '/inference', json=payload), 200)['base_prediction'] == prediction['base_prediction']
    assert client.post(readonly + '/jobs', json={**request, 'request_id': str(uuid4())}).status_code == 403
    assert snapshot(root) == before and len(calls) == 2


@pytest.mark.parametrize('native,mutation', [('sigmoid', 'checksum'), ('sigmoid', 'fit_binding'),
    ('sigmoid', 'config'), ('deep', 'dtype'), ('deep', 'fit_binding'), ('deep', 'config')], indirect=['native'])
def test_native_revision_rejects_reingested_invalid_checkpoint(native, monkeypatch, mutation):
    client, root, sid, run, url = native
    deep = run['model_kind'] == 'deep_fuzzy_feature_learning'
    child = checked(client.post(url + '/fine-tune', json={'revision_id': None, 'epochs': 1, 'config': CONFIG}))
    store = ArtifactStore(root)
    bundle = torch.load(store._blob(child['model_sha256']), weights_only=True)
    if mutation == 'checksum':
        bundle['integrity_sha256'] = '0' * 64
    elif mutation == 'fit_binding':
        if deep:
            bundle['metadata']['preprocessing_identity'] = '0' * 64
        else:
            bundle['metadata']['fit_binding']['preprocessing_identity'] = '0' * 64
    elif mutation == 'dtype':
        key = next(k for k, v in bundle['state_dict'].items() if v.is_floating_point())
        bundle['state_dict'][key] = bundle['state_dict'][key].double()
    else:
        from ruanfis.serialization import _sigmoid_integrity
        bundle['config']['stages'][0]['blocks'][0]['variables'][0]['membership']['centers'][0] += .125
        if deep:
            bundle['metadata']['model_spec']['trained_config'] = bundle['config']
        else:
            bundle['integrity_sha256'] = _sigmoid_integrity(bundle['config'], bundle['state_dict'])
    data = io.BytesIO()
    torch.save(bundle, data)
    artifact = store.ingest_bytes(data.getvalue(), metadata=ArtifactMetadata(
        media_type='application/x-pytorch-model', source_kind='generated',
        parent_artifacts=[run['model_artifact_sha256'], run['preprocessing_artifact_sha256']],
        producer={'component': 'ruflex.application.strict_expert_rules', 'version': '1'}))
    child['model_sha256'] = artifact.sha256
    path = root / 'analyses' / 'strict-expert-rules' / run['run_id'] / 'revisions' / f"{child['revision_id']}.json"
    path.write_text(json.dumps(child), encoding='utf-8')
    calls = fit_trace(monkeypatch)
    assert client.get(url).status_code == 422
    assert client.post(url + '/inference', json={'revision_id': child['revision_id'], 'inputs': {'x': .2, 'z': 1.}}).status_code == 422
    assert client.post(url + '/jobs', json={'revision_id': child['revision_id'], 'epochs': 1}).status_code == 422
    assert checked(client.get(f'/api/projects/{sid}/integrity'), 200)['status'] == 'FAIL'
    assert not calls


@pytest.mark.parametrize('native', ['sigmoid', 'deep'], indirect=True)
def test_native_continuation_refuses_opened_test_gate(native, monkeypatch):
    from ruflex.application.training import record_research_test_access
    client, root, sid, run, url = native
    frozen = _source(root, UUID(run['run_id']))
    record_research_test_access(root, frozen.dataset_fingerprint, [], str(uuid4()))
    calls = fit_trace(monkeypatch)
    payload = {'revision_id': None, 'epochs': 1, 'config': CONFIG, 'request_id': str(uuid4())}
    for suffix in ('/jobs', '/fine-tune'):
        response = client.post(url + suffix, json=payload)
        assert response.status_code == 422 and 'TEST' in response.json()['detail']
    assert calls == []
    assert checked(client.get(url), 200)['revisions'] == []


@pytest.mark.parametrize('native', ['sigmoid', 'deep'], indirect=True)
def test_native_overlay_edit_chain_inference_warm_start_and_reopen(native, monkeypatch):
    from ruflex.application.native_edit_checkpoint import OVERLAY_MEDIA_TYPE, OVERLAY_PRODUCER, read_overlay
    from ruflex.application.strict_expert_rules import _load_empty_bounds_model
    from ruflex.application.expert_package import verify_expert_package
    from test_native_parameter_preview import spec, draft, tree
    from test_native_parameter_commit import commit, bits

    client, root, sid, run, url = native
    deep = run['model_kind'] == 'deep_fuzzy_feature_learning'
    frozen = _source(root, UUID(run['run_id']))
    store = ArtifactStore(root)
    root_hash = run['model_artifact_sha256']
    original_bytes = store._blob(root_hash).read_bytes()
    independent = load_model_bundle(store._blob(root_hash), map_location='cpu').model
    expected = {key: value.clone() for key, value in independent.state_dict().items()}
    calls = fit_trace(monkeypatch)
    original_rng = torch.random.get_rng_state().clone()
    before = tree(root)
    catalog = spec(client, url, None)
    assert set(t['key'] for t in catalog['tensors']) == set(dict(independent.named_parameters()))
    if deep:
        key = 'stages.1.blocks.0.block.variables.0.membership.raw_spreads'
        decision = next(t for t in catalog['tensors'] if t['key'] == 'decision_layer.rule_weights')
        assert decision['coordinate_space'] == 'decision_inputs'
        assert decision['axes'][1]['labels'] == [v.name for v in independent.decision_layer.variables]
    else:
        key = 'stages.0.blocks.0.block.variables.0.membership.slopes'
    assert key in expected
    value = -.5 if float(expected[key][0]) != -.5 else .125
    request = {**draft(catalog, key, str(value)), 'request_id': str(uuid4())}
    preview = checked(client.post(url+'/native-parameters/preview', json={k:v for k,v in request.items() if k != 'request_id'}), 200)
    assert preview['changed_count'] == 1 and tree(root) == before
    assert torch.equal(original_rng, torch.random.get_rng_state())
    child = commit(client, url, request)
    expected[key][0] = value
    assert child['audit']['producer'] == OVERLAY_PRODUCER and child['schema_version'] == 3
    assert child['parent_revision_id'] is None and child['source_model_sha256'] == root_hash
    assert read_overlay(store._blob(child['model_sha256']).read_bytes()).model_dump(mode='json') == child['audit']
    assert json.loads(store._record(child['model_sha256']).read_bytes())['media_type'] == OVERLAY_MEDIA_TYPE
    assert commit(client, url, request) == child
    assert client.post(url+'/native-parameters/commit', json={**request, 'edits': [{**request['edits'][0], 'value': '0.25'}]}).status_code == 409
    restored = _load_empty_bounds_model(root, frozen, child['model_sha256'], generator=torch.Generator()).backend_model
    assert all(bits(t) == bits(restored.state_dict()[k]) for k,t in expected.items())
    assert not calls and torch.equal(original_rng, torch.random.get_rng_state())
    # A bounds-only revision inherits the overlay, and a second edit addresses the exact selected model.
    bound = checked(client.post(url, json={'parent_revision_id': child['revision_id'], 'rules': [
        {'feature':'x', 'operator':'>', 'threshold':.5, 'bound':'lower', 'value':2.}]}))
    assert bound['model_sha256'] == child['model_sha256']
    second_catalog = spec(client, url, bound['revision_id'])
    assert second_catalog['binding']['parent_model_sha256'] == child['model_sha256']
    second_req = {**draft(second_catalog, 'decision_layer.rule_bias', '0.125' if float(expected['decision_layer.rule_bias'][0,0]) != .125 else '0.25'),
                  'request_id': str(uuid4())}
    second = commit(client, url, second_req)
    expected['decision_layer.rule_bias'][0,0] = float(second_req['edits'][0]['value'])
    assert second['rules'] == bound['rules'] and second['parent_revision_id'] == bound['revision_id']
    independent.load_state_dict(expected)
    inputs = {'x':.8,'z':1.}
    matrix = NormalizationArtifact.from_dict(run['normalization']).transform_array(np.array([[.8,1.]]))
    raw = float(independent(torch.as_tensor(matrix, dtype=torch.float32)).detach().reshape(-1)[0])
    payload = {'revision_id':second['revision_id'], 'inputs':inputs}
    prediction = checked(client.post(url+'/predict', json=payload))
    assert prediction['model_sha256'] == second['model_sha256']
    assert prediction['base_prediction'] == pytest.approx(raw, abs=1e-6)
    assert prediction['final_prediction'] == max(raw, 2.)
    assert checked(client.post(url+'/validation', json={'revision_id':second['revision_id']}))['model_sha256'] == second['model_sha256']
    diff = checked(client.get(url+'/compare', params={'baseline_id':child['revision_id'], 'candidate_id':second['revision_id']}),200)
    assert len(diff['native_changes']) == 1
    package = client.get(url+'/packages/'+second['revision_id'])
    assert package.status_code == 200
    # The transport verifier must never deserialize an opaque checkpoint.
    with monkeypatch.context() as context:
        context.setattr(torch, 'load', lambda *a, **k: pytest.fail('Transport verifier executed weights'))
        report = verify_expert_package(package.content)
        assert report['valid'] and not report['authenticity_verified'] and 'canonical declarations' in report['scope']
    tuned = checked(client.post(url+'/fine-tune', json={'revision_id':second['revision_id'], 'epochs':1, 'config':CONFIG}))
    assert len(calls) == 1 and tuned['parent_revision_id'] == second['revision_id']
    assert_same_state(calls[0][1], expected)
    assert load_model_bundle(store._blob(tuned['model_sha256']), map_location='cpu').metadata['input_model_sha256'] == second['model_sha256']
    assert client.get(url+'/packages/'+tuned['revision_id']).status_code == 200
    assert checked(client.get(f'/api/projects/{sid}/integrity'),200)['status'] == 'PASS'
    assert store._blob(root_hash).read_bytes() == original_bytes
    assert not _research_access_path(root, frozen.dataset_fingerprint).exists()
    assert client.post('/api/projects/close', json={'session_id':sid}).status_code == 204
    reopened = checked(client.post('/api/projects/open', json={'path':str(root), 'read_only':True}),200)
    readonly = url.replace(sid, reopened['session_id'])
    before = tree(root)
    assert checked(client.post(readonly+'/inference', json=payload),200)['base_prediction'] == prediction['base_prediction']
    assert spec(client, readonly, second['revision_id'])['binding']['parent_model_sha256'] == second['model_sha256']
    assert client.post(readonly+'/native-parameters/commit', json=second_req).status_code == 403
    assert len(checked(client.get(readonly),200)['revisions']) == 4
    assert tree(root) == before and len(calls) == 1


@pytest.mark.parametrize('native', ['sigmoid', 'deep'], indirect=True)
def test_native_overlay_invalid_edits_and_test_lock(native):
    from test_native_parameter_preview import spec, draft, tree
    from ruflex.application.training import record_research_test_access
    client, root, sid, run, url = native
    catalog = spec(client,url,None)
    req = {**draft(catalog), 'request_id':str(uuid4())}
    before = tree(root)
    for change in ({'expected_before':'ffffffff'}, {'tensor_key':'stages.0.blocks.0.input_indices'}, {'value':'0.1'}):
        response = client.post(url+'/native-parameters/commit', json={**req,'request_id':str(uuid4()),'edits':[{**req['edits'][0],**change}]})
        assert response.status_code in {409,422}
    assert not checked(client.get(url),200)['revisions']
    # Request receipts may persist; model bytes must not be published.
    assert set(k for k in tree(root) if k.startswith('artifacts/sha256/')) == set(k for k in before if k.startswith('artifacts/sha256/'))
    frozen = _source(root, UUID(run['run_id']))
    record_research_test_access(root, frozen.dataset_fingerprint, [], str(uuid4()))
    response = client.post(url+'/native-parameters/commit', json=req)
    assert response.status_code == 422 and 'TEST' in response.json()['detail']
    assert checked(client.get(url),200)['revisions'] == []


@pytest.mark.parametrize('native,damage', [('sigmoid', 'blob'), ('deep', 'record'), ('sigmoid', 'ancestor')], indirect=['native'])
def test_native_overlay_corruption_fails_closed(native, damage, monkeypatch):
    from test_native_parameter_preview import spec, draft, tree
    from test_native_parameter_commit import commit
    client, root, sid, run, url = native
    store = ArtifactStore(root)
    child = commit(client,url,{**draft(spec(client,url,None)), 'request_id':str(uuid4())})
    rid = child['revision_id']
    if damage == 'blob':
        path = store._blob(child['model_sha256'])
        path.write_bytes(path.read_bytes()+b' ')
    elif damage == 'record':
        path = store._record(child['model_sha256'])
        record = json.loads(path.read_bytes())
        record['producer'] = {'component':'foreign', 'version':'2'}
        path.write_text(json.dumps(record))
    else:
        path = store._blob(run['model_artifact_sha256'])
        path.write_bytes(path.read_bytes()+b' ')
    before = tree(root)
    calls = fit_trace(monkeypatch)
    assert client.get(url).status_code == 422
    assert client.post(url+'/native-parameters/spec',json={'revision_id':rid}).status_code == 422
    assert client.post(url+'/inference',json={'revision_id':rid,'inputs':{'x':.8,'z':1.}}).status_code == 422
    assert client.get(url+'/packages/'+rid).status_code == 422
    assert checked(client.get(f'/api/projects/{sid}/integrity'),200)['status'] == 'FAIL'
    assert tree(root) == before and not calls
