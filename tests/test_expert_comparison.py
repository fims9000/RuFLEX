"""Real FastAPI/project/native model integration for explicit pairs."""
import hashlib
import json
from uuid import uuid4

import pytest
import torch
from test_expert_workflow import case
from ruflex.application.artifacts import ArtifactStore, ArtifactMetadata


def tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def save(client, url, rules, parent=None):
    response = client.post(url, json={'parent_revision_id': parent, 'rules': rules})
    assert response.status_code == 201, response.text
    return response.json()


def compare(client, url, a, b):
    return client.get(url + '/compare', params={'baseline_id': a, 'candidate_id': b})


def test_sibling_bounds_same_swapped_read_only_no_writes(case):
    client, root, session, run, url, original = case
    retained = original['rules'][0]
    removed = {**retained, 'rule_id': str(uuid4()), 'feature': 'z', 'value': -1.0}
    added = {**retained, 'rule_id': str(uuid4()), 'feature': 'z', 'value': 2.0}
    modified = {**retained, 'threshold': 0.7000000000000001, 'value': 1.25}
    baseline = save(client, url, [retained, removed], original['revision_id'])
    candidate = save(client, url, [modified, added], original['revision_id'])
    save(client, url, [retained], candidate['revision_id'])
    assert baseline['parent_revision_id'] == candidate['parent_revision_id'] == original['revision_id']
    a, b = baseline['revision_id'], candidate['revision_id']
    before = tree(root)
    response = compare(client, url, a, b)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['schema_version'] == 1 and result['source_run_id'] == run['run_id']
    assert result['baseline']['revision_id'] == a and result['candidate']['revision_id'] == b
    for side, revision_id in [('baseline', a), ('candidate', b)]:
        snapshot = client.get(url + '/native-rules', params={'revision_id': revision_id}).json()
        assert {key: value for key, value in result[side].items() if key != 'mandatory_bounds_sha256'} == {
            key: snapshot[key] for key in result[side] if key != 'mandatory_bounds_sha256'}
        rules = (baseline if side == 'baseline' else candidate)['rules']
        assert result[side]['mandatory_bounds_sha256'] == hashlib.sha256(json.dumps(
            rules, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert result['mandatory_bounds'] == {'added': [added], 'removed': [removed],
        'modified': [{'rule_id': retained['rule_id'], 'before': retained, 'after': modified}]}
    assert result['native_changes'] == []
    swapped = compare(client, url, b, a).json()
    assert swapped['baseline'] == result['candidate'] and swapped['candidate'] == result['baseline']
    assert swapped['mandatory_bounds'] == {'added': [removed], 'removed': [added],
        'modified': [{'rule_id': retained['rule_id'], 'before': modified, 'after': retained}]}
    same = compare(client, url, a, a).json()
    assert same['baseline'] == same['candidate'] == result['baseline']
    assert same['mandatory_bounds'] == {'added': [], 'removed': [], 'modified': []}
    assert same['native_changes'] == []
    assert tree(root) == before
    assert client.post('/api/projects/close', json={'session_id': session}).status_code == 204
    assert compare(client, url, a, b).status_code == 404
    opened = client.post('/api/projects/open', json={'path': str(root), 'read_only': True})
    assert opened.status_code == 200 and opened.json()['read_only']
    readonly = url.replace(session, opened.json()['session_id'])
    before = tree(root)
    assert compare(client, readonly, a, b).json() == result
    assert tree(root) == before


def tune(client, url, revision):
    response = client.post(url + '/fine-tune', json={'revision_id': revision['revision_id'], 'epochs': 1})
    assert response.status_code == 201, response.text
    return response.json()


def test_real_trained_pair_and_parent_compatibility(case):
    client, root, session, run, url, original = case
    child = tune(client, url, original)
    later = save(client, url, [{**child['rules'][0], 'value': 2.0}], child['revision_id'])
    a, b = original['revision_id'], later['revision_id']
    before = tree(root)
    response = compare(client, url, a, b)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['mandatory_bounds']['modified'][0]['after']['value'] == 2.0
    assert result['native_changes']
    assert any('.membership.' in item['address'] for item in result['native_changes'])
    snapshots = [client.get(url + '/native-rules', params={'revision_id': i}).json() for i in (a, b)]
    def values(snapshot):
        assert hashlib.sha256(json.dumps(snapshot['layers'], sort_keys=True, separators=(',', ':'),
                                         allow_nan=False).encode()).hexdigest() == snapshot['rules_sha256']
        return {key: (value, item['parameter_metadata'][key]) for layer in snapshot['layers']
                for item in layer['rules'] + layer['variables'] for key, value in item['parameters'].items()}
    # The shared comparison also fails closed if a snapshot lacks structural binding.
    from ruflex.application.native_rule_inspection import compare_native_snapshots
    with pytest.raises(ValueError, match='structure binding is missing'):
        compare_native_snapshots({k: v for k, v in snapshots[0].items() if k != 'structure_sha256'}, snapshots[1])
    left, right = map(values, snapshots)
    expected = [{'address': key, 'before': value, 'after': right[key][0], 'metadata': metadata}
                for key, (value, metadata) in left.items() if json.dumps(value) != json.dumps(right[key][0])]
    assert result['native_changes'] == expected
    assert result['baseline']['structure_sha256'] == result['candidate']['structure_sha256']
    swapped = compare(client, url, b, a).json()
    assert swapped['native_changes'] == [{**i, 'before': i['after'], 'after': i['before']} for i in expected]
    parent = client.get(url + '/native-parameter-changes/' + child['revision_id'])
    assert parent.status_code == 200, parent.text
    assert parent.json()['changes'] == [{k: v for k, v in i.items() if k != 'metadata'} for i in expected]
    assert tree(root) == before


def test_missing_and_foreign_source(case):
    client, root, session, run, url, original = case
    a = original['revision_id']
    assert client.get(url + '/compare').status_code == 422
    assert client.get(url + '/compare', params={'baseline_id': a}).status_code == 422
    assert compare(client, url, a, 'not-a-uuid').status_code == 422
    assert compare(client, url.replace(run['run_id'], str(uuid4())), a, a).status_code == 404
    assert compare(client, url, a, str(uuid4())).status_code == 404
    assert compare(client, url, str(uuid4()), a).status_code == 404
    other = client.post('/api/projects/training/run', json={
        'session_id': session, 'model_kind': 'flat_neuro_fuzzy', 'max_epochs': 1, 'seed': 43})
    assert other.status_code == 201, other.text
    other_url = url.replace(run['run_id'], other.json()['run_id'])
    foreign = save(client, other_url, original['rules'])
    before = tree(root)
    assert compare(client, url, a, foreign['revision_id']).status_code == 404
    assert compare(client, other_url, a, foreign['revision_id']).status_code == 404
    assert tree(root) == before


def revision_path(root, run, revision):
    return root / 'analyses/strict-expert-rules' / run['run_id'] / 'revisions' / f"{revision['revision_id']}.json"


@pytest.mark.parametrize('field,value', [('source_run_id', str(uuid4())),
    ('preprocessing_sha256', '0' * 64), ('model_sha256', '0' * 64),
    ('source_model_sha256', '0' * 64), ('revision_id', str(uuid4())), ('schema_version', 2)])
def test_rejects_revision_binding(case, field, value):
    client, root, session, run, url, baseline = case
    candidate = save(client, url, baseline['rules'], baseline['revision_id'])
    revision_path(root, run, candidate).write_text(json.dumps({**candidate, field: value}), encoding='utf-8')
    before = tree(root)
    response = compare(client, url, baseline['revision_id'], candidate['revision_id'])
    assert response.status_code == 422, response.text
    assert tree(root) == before


@pytest.mark.parametrize('kind', ['model', 'preprocessing'])
def test_rejects_corrupt_artifact(case, kind):
    client, root, session, run, url, baseline = case
    candidate = save(client, url, baseline['rules'], baseline['revision_id'])
    blob = ArtifactStore(root)._blob(baseline[kind + '_sha256'])
    blob.write_bytes(blob.read_bytes() + b'corrupt')
    before = tree(root)
    response = compare(client, url, baseline['revision_id'], candidate['revision_id'])
    assert response.status_code == 422, response.text
    assert tree(root) == before


@pytest.mark.parametrize('mutation', ['routing', 'antecedent', 'membership_dtype', 'membership_shape', 'foreign_bundle'])
def test_rejects_local_incompatible_or_foreign_checkpoint(case, mutation):
    client, root, session, run, url, baseline = case
    child = tune(client, url, baseline)
    store = ArtifactStore(root)
    checkpoint = torch.load(store._blob(child['model_sha256']), weights_only=True)
    block = checkpoint['config']['stages'][0]['blocks'][0]
    if mutation == 'routing':
        assert len(block['input_indices']) > 1
        block['input_indices'] = list(reversed(block['input_indices']))
    elif mutation == 'antecedent':
        antecedent = block['rule_base'][0]['antecedents'][0]
        antecedent['term_index'] = (antecedent['term_index'] + 1) % len(
            block['variables'][antecedent['variable_index']]['membership']['term_names'])
    elif mutation == 'foreign_bundle':
        checkpoint['metadata']['source_run_id'] = str(uuid4())
    else:
        key = next(k for k in checkpoint['state_dict'] if k.endswith('membership.centers'))
        tensor = checkpoint['state_dict'][key]
        checkpoint['state_dict'][key] = tensor.double() if mutation == 'membership_dtype' else tensor.unsqueeze(0)
    path = root.parent / 'modified-checkpoint.pt'
    torch.save(checkpoint, path)
    ref = store.ingest_file(path, metadata=ArtifactMetadata(
        media_type='application/x-pytorch-model', source_kind='generated', original_name='expert-flat-neuro-fuzzy.pt',
        parent_artifacts=[baseline['model_sha256'], baseline['preprocessing_sha256']],
        producer={'component': 'ruflex.application.strict_expert_rules', 'version': '1'}))
    child['model_sha256'] = ref.sha256
    revision_path(root, run, child).write_text(json.dumps(child), encoding='utf-8')
    before = tree(root)
    response = compare(client, url, baseline['revision_id'], child['revision_id'])
    assert response.status_code == 422, response.text
    expected = 'structures do not align' if mutation in ('routing', 'antecedent') else (
        'bundle metadata' if mutation == 'foreign_bundle' else 'dtype/shape')
    assert expected in response.text, response.text
    assert tree(root) == before


@pytest.mark.parametrize('relative', ['artifacts/sha256', 'objects/artifacts'])
def test_missing_artifact_directory_is_not_recreated(case, relative):
    import shutil
    client, root, session, run, url, baseline = case
    target = root / relative
    shutil.move(str(target), str(root.parent / 'removed-artifact-directory'))
    before = tree(root)
    response = compare(client, url, baseline['revision_id'], baseline['revision_id'])
    assert response.status_code == 422, response.text
    assert not target.exists(), 'Read-only comparison must not create missing storage directories.'
    assert tree(root) == before


def test_signed_zero_and_large_values_survive_actual_checkpoint_comparison(case):
    client, root, session, run, url, parent = case
    left, right = tune(client, url, parent), tune(client, url, parent)
    store = ArtifactStore(root)
    expected = []
    for idx, (revision, sign, large) in enumerate([(left, -0.0, 1e30), (right, 0.0, -1e30)]):
        checkpoint = torch.load(store._blob(revision['model_sha256']), weights_only=True)
        address = 'decision_layer.rule_weights'
        tensor = checkpoint['state_dict'][address]
        tensor[0].reshape(-1)[0] = sign
        tensor[0].reshape(-1)[1] = large
        expected.append(tensor[0].tolist())
        path = root.parent / f'precision-{idx}.pt'
        torch.save(checkpoint, path)
        ref = store.ingest_file(path, metadata=ArtifactMetadata(
            media_type='application/x-pytorch-model', source_kind='generated', original_name='expert-flat-neuro-fuzzy.pt',
            parent_artifacts=[parent['model_sha256'], parent['preprocessing_sha256']],
            producer={'component': 'ruflex.application.strict_expert_rules', 'version': '1'}))
        revision['model_sha256'] = ref.sha256
        revision_path(root, run, revision).write_text(json.dumps(revision), encoding='utf-8')
    before = tree(root)
    response = compare(client, url, left['revision_id'], right['revision_id'])
    assert response.status_code == 200, response.text
    item = next(i for i in response.json()['native_changes'] if i['address'] == 'decision_layer.rule_weights[0]')
    assert json.dumps(item['before']) == json.dumps(expected[0])
    assert json.dumps(item['after']) == json.dumps(expected[1])
    assert '-0.0' in json.dumps(item['before'])
    assert '-0.0' not in json.dumps(item['after'])
    assert item['metadata']['dtype'] == 'torch.float32'
    assert tree(root) == before


def test_bounds_order_only_has_no_content_diff_but_distinct_hash(case):
    client, root, session, run, url, parent = case
    first = parent['rules'][0]
    second = {**first, 'rule_id': str(uuid4()), 'feature': 'z', 'threshold': -0.0}
    a = save(client, url, [first, second], parent['revision_id'])
    b = save(client, url, [second, first], parent['revision_id'])
    c = save(client, url, [first, {**second, 'threshold': 0.0}], parent['revision_id'])
    result = compare(client, url, a['revision_id'], b['revision_id']).json()
    assert result['mandatory_bounds'] == {'added': [], 'removed': [], 'modified': []}
    assert result['baseline']['mandatory_bounds_sha256'] != result['candidate']['mandatory_bounds_sha256']
    result = compare(client, url, a['revision_id'], c['revision_id']).json()
    delta = result['mandatory_bounds']['modified']
    assert len(delta) == 1
    assert json.dumps(delta[0]['before']['threshold']) == '-0.0'
    assert json.dumps(delta[0]['after']['threshold']) == '0.0'
