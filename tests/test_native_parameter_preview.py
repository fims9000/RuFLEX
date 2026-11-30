"""M03.S01: exercise the API on fitted native artifacts and check immutable reads."""
import copy
from decimal import Decimal
import hashlib
import json
import shutil
import struct
from uuid import uuid4

import pytest
import torch

from ruflex.application.artifacts import ArtifactStore
from test_expert_root_continuation import original, checked, tune


def tree(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            for p in root.rglob('*')}


def number(x):
    return {'decimal': str(Decimal.from_float(float(x))), 'bits': struct.pack('>f', x).hex()}


def spec(client, url, revision):
    return checked(client.post(url + '/native-parameters/spec', json={'revision_id': revision}), 200)


def draft(catalog, key='decision_layer.rule_bias', value='-0'):
    tensor = next(t for t in catalog['tensors'] if t['key'] == key)
    cell = tensor['values'][0]
    return {'binding': catalog['binding'], 'edits': [{
        'tensor_key': key, 'index': cell['index'], 'expected_before': cell['raw']['bits'], 'value': value}]}


@pytest.mark.parametrize('selection', ['original', 'bounds', 'child'])
@pytest.mark.parametrize('readonly', [False, True])
def test_exact_spec_and_preview(original, selection, readonly, monkeypatch):
    client, root, session, run, url = original
    child = None
    if selection != 'original':
        child = checked(client.post(url, json={'parent_revision_id': None, 'rules': [
            {'feature': 'x', 'operator': '>', 'threshold': .7, 'bound': 'lower', 'value': 2}]}))
    if selection == 'child':
        child = tune(client, url, child['revision_id'])
        tune(client, url, child['revision_id'])  # newer sibling/descendant is never an implicit selection
    revision = child['revision_id'] if child else None
    digest = child['model_sha256'] if child else run['model_artifact_sha256']
    stored = torch.load(ArtifactStore(root)._blob(digest), weights_only=True, map_location='cpu')['state_dict']
    inspector = checked(client.get(url + '/native-rules', params={'revision_id': revision} if revision else {}), 200)
    if readonly:
        client.post('/api/projects/close', json={'session_id': session}).raise_for_status()
        reopened = checked(client.post('/api/projects/open', json={'path': str(root), 'read_only': True}), 200)
        url = url.replace(session, reopened['session_id'])
    inventory, rng = tree(root), torch.random.get_rng_state().clone()
    from ruanfis.trainer import FuzzyTrainer
    from ruanfis.model import DeepFuzzyFeatureModel
    def forbidden(*args, **kwargs):
        pytest.fail('Preview must not call fit or forward')
    monkeypatch.setattr(FuzzyTrainer, 'fit', forbidden)
    monkeypatch.setattr(DeepFuzzyFeatureModel, 'forward', forbidden)
    catalog = spec(client, url, revision)
    assert catalog['binding']['revision_id'] == revision
    assert catalog['binding']['source_run_id'] == run['run_id']
    assert catalog['binding']['parent_model_sha256'] == digest
    assert catalog['binding']['structure_sha256'] == inspector['structure_sha256']
    assert catalog['bounds'] == (child['rules'] if child else [])
    keys = set()
    for t in catalog['tensors']:
        key = t['key']
        assert key not in keys
        keys.add(key)
        raw = stored[key]
        assert t['shape'] == list(raw.shape) and t['dtype'] == str(raw.dtype)
        assert [len(a['labels']) for a in t['axes']] == list(raw.shape)
        assert len(t['values']) == raw.numel()
        assert len({tuple(c['index']) for c in t['values']}) == raw.numel()
        for c in t['values']:
            assert c['raw'] == number(raw[tuple(c['index'])].item())
    hidden = 'stages.0.blocks.0.block'
    expected_keys = {hidden + '.rule_logits', hidden + '.raw_consequents', 'decision_layer.rule_logits',
                     'decision_layer.rule_bias', 'decision_layer.rule_weights'}
    for prefix, layer_spec in [(hidden, run['model_spec']['feature_block']),
                               ('decision_layer', run['model_spec']['decision_layer'])]:
        for i in range(len(layer_spec['variables'])):
            for field in ('centers', 'raw_spreads'):
                expected_keys.add(f'{prefix}.variables.{i}.membership.{field}')
    assert keys == expected_keys
    key = 'stages.0.blocks.0.block.variables.0.membership.raw_spreads'
    request = draft(catalog, key, '-2.5')
    unchanged = draft(catalog)['edits'][0]
    unchanged['value'] = number(stored[unchanged['tensor_key']][0, 0].item())['decimal']
    request['edits'].append(unchanged)
    response = checked(client.post(url + '/native-parameters/preview', json=request), 200)
    assert response['binding'] == catalog['binding'] and response['bounds'] == catalog['bounds']
    assert response['changed_count'] == 1 and response['preview_only'] is True
    changed, noop = response['changes']
    assert changed['raw_after'] == number(-2.5) and changed['changed'] is True
    # Compare against actual native property on the same layer, including its minimum.
    from ruanfis.memberships import GaussianMembership
    gaussian = GaussianMembership([0], [1], min_spread=run['model_spec']['feature_block']['variables'][0]['membership']['min_spread'])
    with torch.no_grad():
        gaussian.raw_spreads.fill_(-2.5)
    assert changed['effective_after'] == number(gaussian.spreads[0].item())
    assert noop['changed'] is False and noop['raw_before'] == noop['raw_after']
    noop_request = {'binding': catalog['binding'], 'edits': [unchanged]}
    assert checked(client.post(url + '/native-parameters/preview', json=noop_request), 200)['changed_count'] == 0
    assert spec(client, url, revision) == catalog
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert tree(root) == inventory


def test_exact_decimal_limits_and_bad_drafts_are_readonly(original):
    client, root, _, _, url = original
    catalog = spec(client, url, None)
    endpoint = url + '/native-parameters/preview'
    good = draft(catalog)
    before = tree(root)
    for field, value in [('value', v) for v in ('0.1', '1e999', '1e-999', 'NaN', '-Infinity', '1,5', 1, True)] + [
            ('tensor_key', 'missing'), ('tensor_key', 'stages.0.blocks.0.input_indices'), ('index', [0]),
            ('index', [0, 1]), ('index', [-1, 0]), ('index', [True, 0]), ('index', [0.0, 0]),
            ('expected_before', 'ffffffff'), ('effective', '0.5')]:
        bad = copy.deepcopy(good)
        bad['edits'][0][field] = value
        assert client.post(endpoint, json=bad).status_code in (409, 422), (field, value)
    for edits in [[], good['edits'] * 2]:
        assert client.post(endpoint, json={**good, 'edits': edits}).status_code == 422
    for key in ('source_run_id', 'parent_model_sha256', 'structure_sha256', 'preprocessing_sha256', 'bounds_sha256'):
        binding = dict(good['binding'], **{key: str(uuid4()) if key == 'source_run_id' else '0'*64})
        assert client.post(endpoint, json={**good, 'binding': binding}).status_code == 409
    for selection in [{}, {'revision_id': str(uuid4())}, {'revision_id': None, 'path': 'other.pt'}]:
        assert client.post(url+'/native-parameters/spec', json=selection).status_code in (404, 422)
    for value, bits in [('-0', '80000000'), ('+0', '00000000'),
                        (number(torch.finfo(torch.float32).tiny / 2**23)['decimal'], '00000001'),
                        (number(torch.finfo(torch.float32).max)['decimal'], '7f7fffff')]:
        row = checked(client.post(endpoint, json=draft(catalog, value=value)), 200)['changes'][0]
        assert row['raw_after']['bits'] == bits and row['effective_after']['bits'] == bits
    assert tree(root) == before


@pytest.mark.parametrize('damage', ['blob', 'producer', 'preprocessing', 'missing-directory', 'missing-runs', 'foreign-revision'])
def test_rejects_damaged_or_foreign_parent_without_repair(original, damage):
    client, root, _, run, url = original
    child = tune(client, url)
    selected = child['revision_id']
    request = draft(spec(client, url, selected))
    store = ArtifactStore(root)
    if damage == 'blob':
        store._blob(child['model_sha256']).write_bytes(b'broken')
    elif damage == 'producer':
        record = store._record(run['model_artifact_sha256'])
        v = json.loads(record.read_bytes())
        v['source_kind'] = 'upload'
        record.write_text(json.dumps(v))
    elif damage == 'preprocessing':
        store._blob(run['preprocessing_artifact_sha256']).write_bytes(b'{}')
    elif damage == 'missing-directory':
        shutil.rmtree(root/'objects'/'artifacts')
    elif damage == 'missing-runs':
        shutil.rmtree(root/'runs')
    else:
        p = root/'analyses'/'strict-expert-rules'/run['run_id']/'revisions'/f'{selected}.json'
        v = json.loads(p.read_bytes())
        v['source_run_id'] = str(uuid4())
        p.write_text(json.dumps(v))
    before = tree(root)
    assert client.post(url+'/native-parameters/preview', json=request).status_code in (404, 409, 422)
    assert tree(root) == before


def replace_checkpoint(root, run, modify):
    """Rebind a genuine fitted fixture after changing one aspect of its bundle."""
    from io import BytesIO
    from ruflex.application.artifacts import ArtifactMetadata
    store = ArtifactStore(root)
    digest = run['model_artifact_sha256']
    record = json.loads(store._record(digest).read_bytes())
    metadata = ArtifactMetadata.model_validate({k: record[k] for k in ArtifactMetadata.model_fields})
    bundle = torch.load(store._blob(digest), weights_only=True, map_location='cpu')
    modify(bundle)
    buffer = BytesIO()
    torch.save(bundle, buffer)
    new_digest = store.ingest_bytes(buffer.getvalue(), metadata=metadata).sha256
    path = root / 'runs' / (run['run_id'] + '.json')
    path.write_text(json.dumps({**json.loads(path.read_bytes()), 'model_artifact_sha256': new_digest}))


@pytest.mark.parametrize('sign', [0., -0.])
def test_existing_signed_zero_expected_before_and_noop(original, sign):
    client, root, _, run, url = original
    replace_checkpoint(root, run, lambda bundle: bundle['state_dict']['decision_layer.rule_bias'][0].fill_(sign))
    before = tree(root)
    catalog = spec(client, url, None)
    endpoint = url + '/native-parameters/preview'
    same = draft(catalog, value=str(sign))
    assert same['edits'][0]['expected_before'] == number(sign)['bits']
    assert checked(client.post(endpoint, json=same), 200)['changed_count'] == 0
    flipped = draft(catalog, value=str(-sign))
    row = checked(client.post(endpoint, json=flipped), 200)['changes'][0]
    assert row['changed'] and row['raw_before'] == number(sign) and row['raw_after'] == number(-sign)
    same['edits'][0]['expected_before'] = number(-sign)['bits']
    assert client.post(endpoint, json=same).status_code == 409
    assert tree(root) == before


@pytest.mark.parametrize('damage', ['dtype', 'shape', 'term-name', 'min-spread', 'output-name', 'missing-index-row', 'index-type', 'foreign-root'])
def test_rejects_well_formed_but_inconsistent_evidence(original, damage):
    import sqlite3
    client, root, session, run, url = original
    original_request = draft(spec(client, url, None))
    def corrupt(bundle):
        key = 'decision_layer.rule_bias'
        if damage == 'dtype':
            bundle['state_dict'][key] = bundle['state_dict'][key].double()
        elif damage == 'shape':
            bundle['state_dict'][key] = bundle['state_dict'][key].view(-1)
        elif damage == 'output-name':
            bundle['config']['decision_layer']['output_names'][0] = 'foreign-target'
        else:
            m = bundle['config']['stages'][0]['blocks'][0]['variables'][0]['membership']
            if damage == 'term-name':
                m['term_names'][0] = 'foreign-term'
            else:
                m['min_spread'] *= 2
    if damage in ('missing-index-row', 'index-type'):
        with sqlite3.connect(root / 'artifacts' / 'index.sqlite') as db:
            sql = ('DELETE FROM artifacts' if damage == 'missing-index-row' else
                   "UPDATE artifacts SET media_type='other/type'") + ' WHERE sha256=?'
            db.execute(sql, (run['model_artifact_sha256'],))
    elif damage == 'foreign-root':
        other = checked(client.post('/api/projects/training/run', json={'session_id': session,
                        'model_kind': 'flat_neuro_fuzzy', 'max_epochs': 2, 'seed': 73, 'split_seed': 42}))
        file = root / 'runs' / (run['run_id'] + '.json')
        file.write_text(json.dumps({**json.loads(file.read_bytes()), 'model_artifact_sha256': other['model_artifact_sha256']}))
    else:
        replace_checkpoint(root, run, corrupt)
    before = tree(root)
    assert client.post(url + '/native-parameters/spec', json={'revision_id': None}).status_code == 422
    assert client.post(url + '/native-parameters/preview', json=original_request).status_code in (409, 422)
    assert tree(root) == before


def test_uploaded_checkpoint_is_rejected_before_decoding(original, monkeypatch):
    from ruflex.application import native_parameter_preview, strict_expert_rules
    client, root, _, run, url = original
    catalog = spec(client, url, None)
    store = ArtifactStore(root)
    path = store._record(run['model_artifact_sha256'])
    record = json.loads(path.read_bytes())
    path.write_text(json.dumps({**record, 'source_kind': 'upload'}))
    store.rebuild_index()  # A genuinely indexed upload, with the old training producer still present.
    before = tree(root)
    def forbid(*args, **kwargs):
        pytest.fail('An uploaded model must be rejected before tensor decoding')
    monkeypatch.setattr(native_parameter_preview, '_native_weights', forbid)
    monkeypatch.setattr(strict_expert_rules, '_native_weights', forbid)
    assert client.post(url + '/native-parameters/spec', json={'revision_id': None}).status_code == 422
    assert client.post(url + '/native-parameters/preview', json=draft(catalog)).status_code == 422
    assert tree(root) == before


def test_multiple_distinct_addresses_and_effective_transforms(original):
    client, root, _, run, url = original
    catalog = spec(client, url, None)
    endpoint = url + '/native-parameters/preview'
    edits = []
    effective = []
    for tensor in catalog['tensors']:
        cell = tensor['values'][-1]
        edits.append({'tensor_key': tensor['key'], 'index': cell['index'], 'expected_before': cell['raw']['bits'], 'value': '0.125'})
        candidate = torch.tensor(0.125)
        if tensor['key'].endswith(('rule_logits', 'raw_consequents')):
            assert tensor['transform'] == 'sigmoid'
            candidate = torch.sigmoid(candidate)
        elif tensor['key'].endswith('raw_spreads'):
            assert tensor['transform'] == 'softplus_min_spread'
            layer = 'decision_layer' if tensor['coordinate_space'] == 'hidden_concepts' else 'feature_block'
            variable = int(tensor['key'].split('.variables.')[1].split('.')[0])
            minimum = run['model_spec'][layer]['variables'][variable]['membership']['min_spread']
            candidate = torch.nn.functional.softplus(candidate) + minimum
        else:
            assert tensor['transform'] == 'identity'
        effective.append(number(candidate.item()))
    before = tree(root)
    request = {'binding': catalog['binding'], 'edits': edits}
    result = checked(client.post(endpoint, json=request), 200)
    assert [(row['tensor_key'], row['index'], row['raw_after'], row['effective_after']) for row in result['changes']] == [
        (edit['tensor_key'], edit['index'], number(0.125), after) for edit, after in zip(edits, effective, strict=True)]
    bad = copy.deepcopy(request)
    bad['edits'][-1]['expected_before'] = 'ffffffff'
    assert client.post(endpoint, json=bad).status_code == 409
    assert spec(client, url, None) == catalog
    assert tree(root) == before
