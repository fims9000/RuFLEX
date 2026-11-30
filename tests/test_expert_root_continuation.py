"""Real FastAPI/native model tests for explicit original and empty-bound versions."""
import hashlib
import io
import json
from threading import Event
from uuid import UUID, uuid4, uuid5
import zipfile

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ruflex.api.main import app
from ruflex.application.artifacts import ArtifactStore, ArtifactMetadata
from ruflex.application.expert_package import verify_expert_package
from ruflex.application.expert_requests import _connect
from ruflex.application.jobs import JobStatus, load_job, persist_job
from ruflex.application.strict_expert_rules import FuzzyTrainer, _source, original_numeric_split
from ruflex.application.training import _run_path
from ruflex.domain.strict_expert_rules import ExpertModelRevision
from test_expert_workflow import wait_for_job
from test_expert_fine_tune_config import CONFIG, canonical_hash, defaults, path_for


def checked(response, status=201):
    assert response.status_code == status, response.text
    return response.json()


@pytest.fixture
def original(tmp_path):
    client = TestClient(app)
    root = tmp_path / 'root-continuation'
    session = checked(client.post('/api/projects', json={'path': str(root), 'name': 'Root continuation'}))['session_id']
    csv = 'x,z,target\n' + ''.join(f'{i/40},{i%5},{i/80}\n' for i in range(40))
    checked(client.post('/api/projects/dataset/confirm', json={
        'session_id': session, 'csv_text': csv, 'target': 'target', 'task': 'regression'}), 200)
    run = checked(client.post('/api/projects/training/run', json={
        'session_id': session, 'model_kind': 'flat_neuro_fuzzy', 'max_epochs': 2, 'seed': 42}))
    url = f"/api/projects/{session}/training/{run['run_id']}/expert-rules"
    assert client.get(url).json() == {'revisions': [], 'predictions': []}
    return client, root, session, run, url


def root_binding(run):
    return {'model_sha256': run['model_artifact_sha256'],
            'preprocessing_sha256': run['preprocessing_artifact_sha256'],
            'dataset_sha256': run['dataset_artifact_sha256'], 'split_identity': run['split']['split_identity']}


def fit_trace(monkeypatch):
    real_fit = FuzzyTrainer.fit
    calls = []

    def observed(self, *args, **kwargs):
        calls.append((self.config, {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
                      tuple(value.detach().cpu().clone() for value in args)))
        return real_fit(self, *args, **kwargs)

    monkeypatch.setattr(FuzzyTrainer, 'fit', observed)
    return calls


def assert_same_state(left, right):
    assert left.keys() == right.keys()
    for key in left:
        assert left[key].dtype == right[key].dtype and left[key].shape == right[key].shape
        assert torch.equal(left[key], right[key]), key


def snapshot(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def tune(client, url, selection=None, **overrides):
    return checked(client.post(url + '/fine-tune', json={'revision_id': selection, 'epochs': 1, **overrides}))


@pytest.mark.parametrize('transport', ['fine-tune', 'jobs'])
@pytest.mark.parametrize('explicit', [False, True])
def test_root_exact_weights_config_and_recovery(original, monkeypatch, transport, explicit):
    client, root, _, run, url = original
    store = ArtifactStore(root)
    initial = {digest: store._blob(digest).read_bytes() for digest in (
        run['model_artifact_sha256'], run['preprocessing_artifact_sha256'], run['dataset_artifact_sha256'])}
    before = snapshot(root)
    calls = fit_trace(monkeypatch)
    payload = {'revision_id': None, 'epochs': 2, 'request_id': str(uuid4())}
    config = CONFIG if explicit else defaults(run)
    if explicit:
        payload['config'] = config
    effective = {'revision_id': None, 'epochs': 2, 'config': config, 'root_binding': root_binding(run)}
    first = checked(client.post(f'{url}/{transport}', json=payload))
    if transport == 'jobs':
        job = wait_for_job(client, url, payload['request_id'])
        assert job['status'] == 'succeeded', job
        assert job['request'] == {'run_id': run['run_id'], **effective}
        child = checked(client.get(url), 200)['revisions'][0]
        assert child['revision_id'] == job['output']['revision_id'] == str(uuid5(UUID(payload['request_id']), 'expert-revision'))
        saved = load_job(root, UUID(payload['request_id']))
        saved.status = JobStatus.RUNNING
        saved.output = {}
        persist_job(root, saved)
        recovered = wait_for_job(client, url, payload['request_id'])
        assert recovered['status'] == 'succeeded' and recovered['output'] == job['output']
    else:
        child = first
        with _connect(root) as db:
            row = db.execute('SELECT payload_hash,output_id FROM requests WHERE request_id=?', (payload['request_id'],)).fetchone()
            assert row == (canonical_hash(effective), child['revision_id'])
            db.execute('UPDATE requests SET result_json=NULL WHERE request_id=?', (payload['request_id'],))
    assert child['schema_version'] == 2 and child['parent_revision_id'] is None and child['rules'] == []
    assert child['source_run_id'] == run['run_id'] and child['source_model_sha256'] == run['model_artifact_sha256']
    assert child['model_sha256'] != run['model_artifact_sha256']
    assert child['preprocessing_sha256'] == run['preprocessing_artifact_sha256']
    assert child['split_identity'] == run['split']['split_identity']
    assert child['fine_tuning_config'] == config and child['fine_tuning_epochs'] == 2
    assert {k: child['fine_tuning_summary'][k] for k in config} == config
    assert len(calls) == 1
    cfg, weights, data = calls[0]
    assert (cfg.max_epochs, cfg.learning_rate, cfg.batch_size, cfg.patience, cfg.shuffle, cfg.device) == (
        2, config['learning_rate'], config['batch_size'], config['patience'], False, 'cpu')
    assert_same_state(weights, torch.load(io.BytesIO(initial[run['model_artifact_sha256']]), weights_only=True)['state_dict'])
    frozen = _source(root, UUID(run['run_id']))
    split = original_numeric_split(root, frozen, frozen.split.split_identity)
    assert len(data) == 4
    for actual, expected in zip(data, (split.train_features, split.train_targets,
                                       split.validation_features, split.validation_targets), strict=True):
        assert torch.equal(actual, torch.as_tensor(expected, dtype=torch.float32))
    artifact = torch.load(store._blob(child['model_sha256']), weights_only=True, map_location='cpu')
    assert artifact['metadata'] == {'source_run_id': run['run_id'], 'parent_revision_id': None,
        'split_identity': run['split']['split_identity'], 'expert_rules': [], 'revision_schema_version': 2,
        'input_model_sha256': run['model_artifact_sha256'], 'fine_tuning_config': {'epochs': 2, **config}}
    assert json.loads(store._record(child['model_sha256']).read_bytes())['parent_artifacts'] == [
        run['model_artifact_sha256'], run['preprocessing_artifact_sha256']]
    replay = checked(client.post(f'{url}/{transport}', json=payload))
    assert (replay['output']['revision_id'] if transport == 'jobs' else replay['revision_id']) == child['revision_id']
    for changes in ({'revision_id': child['revision_id']}, {'epochs': 3},
                    {'config': {**config, 'learning_rate': config['learning_rate'] / 2}}):
        assert client.post(f'{url}/{transport}', json={**payload, **changes}).status_code == 409
    assert len(calls) == 1 and len(checked(client.get(url), 200)['revisions']) == 1
    assert all(store._blob(digest).read_bytes() == content for digest, content in initial.items())
    after = snapshot(root)
    for path, digest in before.items():
        if not path.startswith('jobs/') and path != 'artifacts/index.sqlite':
            assert after[path] == digest, path
    assert not list((root / 'analyses/final-tests').glob('*.json'))


def test_child_continuation_explicit_parent_and_all_read_paths(original, monkeypatch):
    client, root, session, run, url = original
    child = tune(client, url, config=CONFIG)
    sibling = tune(client, url, config={**CONFIG, 'learning_rate': .02})
    calls = fit_trace(monkeypatch)
    grandchild = tune(client, url, child['revision_id'], config={**CONFIG, 'batch_size': 5})
    assert grandchild['schema_version'] == 2 and grandchild['rules'] == []
    assert grandchild['parent_revision_id'] == child['revision_id'] != sibling['revision_id']
    store = ArtifactStore(root)
    assert_same_state(calls[0][1], torch.load(store._blob(child['model_sha256']), weights_only=True)['state_dict'])
    bundle = torch.load(store._blob(grandchild['model_sha256']), weights_only=True)
    assert bundle['metadata']['input_model_sha256'] == child['model_sha256']
    assert bundle['metadata']['parent_revision_id'] == child['revision_id']
    assert bundle['metadata']['expert_rules'] == []
    for revision in (child, grandchild):
        rid = revision['revision_id']
        native = checked(client.get(url + '/native-rules', params={'revision_id': rid}), 200)
        assert native['model_sha256'] == revision['model_sha256']
        changes = checked(client.get(url + '/native-parameter-changes/' + rid), 200)
        assert changes['parent_model_sha256'] == (run['model_artifact_sha256'] if revision == child else child['model_sha256'])
        package = client.get(url + '/packages/' + rid)
        assert package.status_code == 200, package.text
        verified = verify_expert_package(package.content)
        assert verified['valid'] and not verified['fine_tuning_available']
        assert verified['revisions'] == (1 if revision == child else 2)
        prediction = checked(client.post(url + '/predict', json={'revision_id': rid, 'inputs': {'x': .8, 'z': 2}}))
        assert prediction['base_prediction'] == prediction['final_prediction'] and prediction['matched_rule_ids'] == []
        batch = checked(client.post(url + '/batches', json={'revision_id': rid, 'csv_text': 'x,z\n0.8,2\n'}))
        assert batch['base_predictions'] == batch['final_predictions'] and batch['matched_rule_ids'] == [[]]
        assert client.get(f"{url}/batches/{batch['batch_id']}/csv").status_code == 200
        validation = checked(client.post(url + '/validation', json={'revision_id': rid}))
        assert validation['base_metrics'] == validation['final_metrics']
        assert validation['split_identity'] == run['split']['split_identity']
        assert len(validation['inputs']) == run['split']['validation_count']
    diff = checked(client.get(url + '/compare', params={'baseline_id': child['revision_id'], 'candidate_id': grandchild['revision_id']}), 200)
    assert diff['mandatory_bounds'] == {'added': [], 'removed': [], 'modified': []}
    assert diff['baseline']['model_sha256'] == child['model_sha256']
    assert diff['candidate']['model_sha256'] == grandchild['model_sha256']
    # Add a real bound; last-bound removal remains rejected by the old endpoint.
    bound = {'feature': 'x', 'operator': '>', 'threshold': .7, 'bound': 'lower', 'value': 1.}
    edited = checked(client.post(url, json={'parent_revision_id': grandchild['revision_id'], 'rules': [bound]}))
    assert edited['schema_version'] == 1 and edited['model_sha256'] == grandchild['model_sha256']
    assert client.post(url, json={'parent_revision_id': edited['revision_id'], 'rules': []}).status_code == 422
    bounded = tune(client, url, edited['revision_id'])
    assert bounded['schema_version'] == 1 and bounded['rules'] == edited['rules']
    package = client.get(url + '/packages/' + bounded['revision_id'])
    assert package.status_code == 200 and verify_expert_package(package.content)['revisions'] == 4
    graph = checked(client.get(f'/api/projects/{session}/lineage'), 200)
    assert any(e['source'] == 'expert-revision:' + child['revision_id'] and e['target'] == 'expert-revision:' + grandchild['revision_id'] for e in graph['edges'])
    assert any(e['source'] == 'run:' + run['run_id'] and e['target'] == 'expert-revision:' + child['revision_id'] and e['relation'] == 'parent_of' for e in graph['edges'])
    assert next(n for n in graph['nodes'] if n['id'] == 'expert-revision:' + child['revision_id'])['label'].startswith('Версия дообучения без границ')
    integrity = checked(client.get(f'/api/projects/{session}/integrity'), 200)
    assert not [i for i in integrity['issues'] if i['code'] == 'STRICT_EXPERT_EVIDENCE_INVALID'], integrity
    assert client.post('/api/projects/close', json={'session_id': session}).status_code == 204
    opened = checked(client.post('/api/projects/open', json={'path': str(root), 'read_only': True}), 200)
    readonly = url.replace(session, opened['session_id'])
    before = snapshot(root)
    assert child in checked(client.get(readonly), 200)['revisions']
    assert client.get(readonly + '/packages/' + grandchild['revision_id']).status_code == 200
    assert client.get(readonly + '/compare', params={'baseline_id': child['revision_id'], 'candidate_id': grandchild['revision_id']}).status_code == 200
    for action in ('fine-tune', 'jobs'):
        assert client.post(readonly + '/' + action, json={'revision_id': None, 'epochs': 1}).status_code == 403
    assert snapshot(root) == before


@pytest.mark.parametrize('transport', ['fine-tune', 'jobs'])
def test_explicit_selection_and_missing_or_foreign_revisions(original, monkeypatch, transport):
    client, root, session, run, url = original
    # Missing is never interpreted as root, and a malformed UUID is not null.
    for payload in ({'epochs': 1}, {'revision_id': 'None', 'epochs': 1},
                    {'revision_id': '', 'epochs': 1}):
        assert client.post(url + '/' + transport, json=payload).status_code == 422
    other = checked(client.post('/api/projects/training/run', json={
        'session_id': session, 'model_kind': 'flat_neuro_fuzzy', 'max_epochs': 1, 'seed': 43}))
    other_url = url.replace(run['run_id'], other['run_id'])
    foreign = tune(client, other_url)
    calls = fit_trace(monkeypatch)
    for wrong in (str(uuid4()), foreign['revision_id']):
        assert client.post(url + '/' + transport, json={'revision_id': wrong, 'epochs': 1}).status_code == 404
    wrong_url = url.replace(run['run_id'], str(uuid4()))
    assert client.post(wrong_url + '/' + transport, json={'revision_id': None, 'epochs': 1}).status_code == 404
    assert calls == [] and checked(client.get(url), 200)['revisions'] == []


@pytest.mark.parametrize('transport', ['fine-tune', 'jobs'])
@pytest.mark.parametrize('corruption', ['missing_model', 'model_hash', 'preprocessing_hash', 'wrong_root_parents', 'wrong_structure'])
def test_root_rejects_missing_or_misbound_source_before_fit(original, monkeypatch, transport, corruption):
    client, root, _, run, url = original
    store = ArtifactStore(root)
    model_path = store._blob(run['model_artifact_sha256'])
    if corruption == 'missing_model':
        model_path.unlink()
    elif corruption == 'model_hash':
        model_path.write_bytes(model_path.read_bytes() + b'wrong')
    elif corruption == 'preprocessing_hash':
        path = store._blob(run['preprocessing_artifact_sha256'])
        path.write_bytes(path.read_bytes() + b'wrong')
    elif corruption == 'wrong_root_parents':
        path = store._record(run['model_artifact_sha256'])
        metadata = json.loads(path.read_bytes())
        metadata['parent_artifacts'][0] = '0' * 64
        path.write_text(json.dumps(metadata), encoding='utf-8')
    else:
        # Correct SHA/record, but wrong frozen input routing in a real tensor bundle.
        bundle = torch.load(model_path, weights_only=True)
        block = bundle['config']['stages'][0]['blocks'][0]
        block['input_indices'] = list(reversed(block['input_indices']))
        temporary = root.parent / 'incompatible.pt'
        torch.save(bundle, temporary)
        ref = store.ingest_file(temporary, metadata=ArtifactMetadata(
            source_kind='generated', media_type='application/x-pytorch-model',
            parent_artifacts=[run['dataset_artifact_sha256'], run['preprocessing_artifact_sha256']]))
        run_path = _run_path(root, UUID(run['run_id']))
        persisted = json.loads(run_path.read_bytes())
        persisted['model_artifact_sha256'] = ref.sha256
        run_path.write_text(json.dumps(persisted), encoding='utf-8')
    calls = fit_trace(monkeypatch)
    response = client.post(url + '/' + transport, json={'revision_id': None, 'epochs': 1, 'request_id': str(uuid4())})
    assert response.status_code in (404, 422), response.text
    assert calls == []
    assert not list((root / 'analyses/strict-expert-rules' / run['run_id'] / 'revisions').glob('*.json'))


@pytest.mark.parametrize('mutation', ['source_model_sha256', 'source_run_id', 'parent_revision_id', 'preprocessing_sha256',
                                      'split_identity', 'schema_version', 'missing_config', 'wrong_input_sha',
                                      'wrong_bundle_parent', 'wrong_bundle_structure', 'wrong_bundle_dtype'])
def test_corrupt_schema2_child_rejected_by_history_package_and_recovery(original, monkeypatch, mutation):
    client, root, _, run, url = original
    request = {'revision_id': None, 'epochs': 1, 'request_id': str(uuid4()), 'config': CONFIG}
    child = checked(client.post(url + '/fine-tune', json=request))
    path = path_for(root, run, child['revision_id'])
    store = ArtifactStore(root)
    if mutation in {'source_model_sha256', 'preprocessing_sha256', 'split_identity'}:
        child[mutation] = '0' * 64
    elif mutation in {'source_run_id', 'parent_revision_id'}:
        child[mutation] = str(uuid4())
    elif mutation == 'schema_version':
        child['schema_version'] = 1
    elif mutation == 'missing_config':
        child.pop('fine_tuning_config')
    else:
        bundle = torch.load(store._blob(child['model_sha256']), weights_only=True)
        if mutation == 'wrong_input_sha':
            bundle['metadata']['input_model_sha256'] = '0' * 64
        elif mutation == 'wrong_bundle_parent':
            bundle['metadata']['parent_revision_id'] = str(uuid4())
        elif mutation == 'wrong_bundle_structure':
            bundle['config']['decision_layer']['rule_base'][0]['name'] += '-different'
        else:
            tensor = next(iter(bundle['state_dict']))
            bundle['state_dict'][tensor] = bundle['state_dict'][tensor].double()
        temporary = root.parent / 'forged.pt'
        torch.save(bundle, temporary)
        ref = store.ingest_file(temporary, metadata=ArtifactMetadata(
            media_type='application/x-pytorch-model', source_kind='generated',
            parent_artifacts=[run['model_artifact_sha256'], run['preprocessing_artifact_sha256']],
            producer={'component': 'ruflex.application.strict_expert_rules', 'version': '1'}))
        child['model_sha256'] = ref.sha256
    path.write_text(json.dumps(child), encoding='utf-8')
    calls = fit_trace(monkeypatch)
    assert client.get(url).status_code in (404, 422)
    assert client.get(url + '/packages/' + child['revision_id']).status_code in (404, 422)
    # Remove result receipt so recovery has to inspect the actual saved model.
    with _connect(root) as db:
        db.execute('UPDATE requests SET result_json=NULL WHERE request_id=?', (request['request_id'],))
    assert client.post(url + '/fine-tune', json=request).status_code in (409, 422)
    assert calls == []


def test_root_cancel_retries_never_refit_or_publish(original, monkeypatch):
    client, root, _, run, url = original
    entered, release = Event(), Event()
    real = FuzzyTrainer.fit
    calls = []

    def delayed(self, *args, **kwargs):
        calls.append(1)
        entered.set()
        assert release.wait(10)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(FuzzyTrainer, 'fit', delayed)
    payload = {'revision_id': None, 'epochs': 1, 'request_id': str(uuid4()), 'config': CONFIG}
    try:
        checked(client.post(url + '/jobs', json=payload))
        assert entered.wait(5)
        checked(client.post(f"{url}/jobs/{payload['request_id']}/cancel", json={}), 200)
    finally:
        release.set()
    job = wait_for_job(client, url, payload['request_id'])
    assert job['status'] == 'cancelled' and not job['output']
    before = snapshot(root)
    assert checked(client.post(url + '/jobs', json=payload))['status'] == 'cancelled'
    assert checked(client.post(f"{url}/jobs/{payload['request_id']}/resume", json={}), 200)['status'] == 'cancelled'
    assert client.post(url + '/jobs', json={**payload, 'epochs': 2}).status_code == 409
    assert snapshot(root) == before and calls == [1]
    assert checked(client.get(url), 200)['revisions'] == []


@pytest.mark.parametrize('mutation', ['missing_selection', 'invalid_selection', 'missing_config', 'wrong_root', 'wrong_artifact_parent', 'wrong_config'])
def test_published_root_job_rejects_misbound_receipt(original, monkeypatch, mutation):
    client, root, _, run, url = original
    payload = {'revision_id': None, 'epochs': 1, 'request_id': str(uuid4()), 'config': CONFIG}
    checked(client.post(url + '/jobs', json=payload))
    job = wait_for_job(client, url, payload['request_id'])
    assert job['status'] == 'succeeded'
    saved = load_job(root, UUID(payload['request_id']))
    child = checked(client.get(url), 200)['revisions'][0]
    if mutation == 'missing_selection':
        saved.request.pop('revision_id')
    elif mutation == 'invalid_selection':
        saved.request['revision_id'] = []
    elif mutation == 'missing_config':
        saved.request.pop('config')
    elif mutation == 'wrong_root':
        saved.request['root_binding']['model_sha256'] = '0' * 64
    elif mutation == 'wrong_config':
        saved.request['config']['batch_size'] = 8
    else:
        record_path = ArtifactStore(root)._record(child['model_sha256'])
        record = json.loads(record_path.read_bytes())
        record['parent_artifacts'][0] = run['dataset_artifact_sha256']
        record_path.write_text(json.dumps(record), encoding='utf-8')
    saved.status = JobStatus.RUNNING
    saved.output = {}
    persist_job(root, saved)
    calls = fit_trace(monkeypatch)
    assert checked(client.get(f"{url}/jobs/{payload['request_id']}"), 200)['status'] == 'failed'
    assert checked(client.post(f"{url}/jobs/{payload['request_id']}/resume", json={}), 200)['status'] == 'failed'
    assert calls == []


def test_schema2_static_package_and_domain_reject_invalid_declarations(original, monkeypatch):
    client, root, _, run, url = original
    child = tune(client, url)
    package = client.get(url + '/packages/' + child['revision_id'])
    assert package.status_code == 200, package.text
    with zipfile.ZipFile(io.BytesIO(package.content)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    # Verify the package using no deserialization, even for schema 2.
    def prohibited(*args, **kwargs):
        raise AssertionError('Static verifier must never deserialize models')
    monkeypatch.setattr(torch, 'load', prohibited)
    assert verify_expert_package(package.content)['valid']
    for change in ({'schema_version': 1}, {'fine_tuning_summary': None}, {'fine_tuning_config': None},
                   {'fine_tuning_epochs': None}, {'rules': [{'feature': 'x', 'operator': '>', 'threshold': .7, 'bound': 'lower', 'value': 1.}]}):
        with pytest.raises(ValidationError):
            ExpertModelRevision.model_validate({**child, **change})
    # Recompute archive checksums so declaration validation, not the outer hash,
    # must detect an invalid root and an incomplete saved parent.
    for change in ({'schema_version': 1}, {'parent_revision_id': str(uuid4())},
                   {'model_sha256': run['model_artifact_sha256']}, {'fine_tuning_config': None}):
        rewritten = dict(entries)
        name = f"revisions/{child['revision_id']}.json"
        rewritten[name] = json.dumps({**child, **change}).encode()
        manifest = json.loads(rewritten['manifest.json'])
        manifest['entries'][name] = {'sha256': hashlib.sha256(rewritten[name]).hexdigest(), 'size_bytes': len(rewritten[name])}
        rewritten['manifest.json'] = json.dumps(manifest).encode()
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            for key, value in rewritten.items():
                archive.writestr(key, value)
        with pytest.raises(ValueError):
            verify_expert_package(stream.getvalue())


def test_root_job_pins_original_source_before_execution(original, monkeypatch):
    from ruflex.application.evidence_jobs import _new_job
    from ruflex.application.expert_jobs import _execute
    client, root, session, run, url = original
    run_id = UUID(run['run_id'])
    request_id = uuid4()
    job = _new_job('expert_fine_tune', job_id=request_id, request={
        'run_id': run['run_id'], 'revision_id': None, 'epochs': 1, 'config': CONFIG,
        'root_binding': root_binding(run)})
    persist_job(root, job)
    # A different valid blob from a second real run, not a fake model; the
    # selected run UUID remains the same, so an unpinned root job could refit it.
    other = checked(client.post('/api/projects/training/run', json={
        'session_id': session, 'model_kind': 'flat_neuro_fuzzy', 'max_epochs': 1, 'seed': 43}))
    path = _run_path(root, run_id)
    data = json.loads(path.read_bytes())
    data['model_artifact_sha256'] = other['model_artifact_sha256']
    path.write_text(json.dumps(data), encoding='utf-8')
    calls = fit_trace(monkeypatch)
    _execute(root, run_id, request_id)
    assert checked(client.get(f'{url}/jobs/{request_id}'), 200)['status'] == 'failed'
    assert calls == []
    assert client.post(url + '/jobs', json={'revision_id': None, 'epochs': 1, 'config': CONFIG,
                                           'request_id': str(request_id)}).status_code == 409


def test_read_only_root_child_inference_does_not_write_or_fit(original, monkeypatch):
    client, root, session, run, url = original
    child = tune(client, url)
    inputs = {'x': .8, 'z': 1.}
    payload = {'revision_id': child['revision_id'], 'inputs': inputs}
    saved = checked(client.post(url + '/predict', json=payload))
    assert client.post('/api/projects/close', json={'session_id': session}).status_code == 204
    reopened = checked(client.post('/api/projects/open', json={'path': str(root), 'read_only': True}), 200)
    readonly = url.replace(session, reopened['session_id'])
    before = snapshot(root)
    calls = fit_trace(monkeypatch)
    assert client.post(readonly + '/predict', json=payload).status_code == 403
    result = checked(client.post(readonly + '/inference', json=payload), 200)
    for key in ('source_run_id', 'revision_id', 'model_sha256', 'inputs', 'base_prediction', 'final_prediction', 'matched_rule_ids'):
        assert result[key] == saved[key]
    assert result['matched_rule_ids'] == []
    assert client.post(readonly + '/inference', json={'inputs': inputs}).status_code == 422
    assert client.post(readonly + '/inference', json={**payload, 'revision_id': str(uuid4())}).status_code == 404
    assert client.post(readonly + '/inference', json={**payload, 'inputs': {'x': .8}}).status_code == 422
    root_result = checked(client.post(readonly + '/inference', json={**payload, 'revision_id': None}), 200)
    assert root_result['revision_id'] is None and root_result['model_sha256'] == run['model_artifact_sha256']
    assert not calls and snapshot(root) == before
