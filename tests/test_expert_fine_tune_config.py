"""Effective warm-start settings, real FastAPI jobs and legacy recovery."""
import hashlib
import json
from uuid import UUID, uuid4, uuid5

import pytest
import torch

from test_expert_workflow import case, wait_for_job
from ruflex.application.artifacts import ArtifactMetadata, ArtifactStore
from ruflex.application.expert_requests import _connect
from ruflex.application.jobs import Job, JobStatus, persist_job
from ruflex.application.strict_expert_rules import FuzzyTrainer, fine_tune_expert
from ruflex.application.expert_package import verify_expert_package


CONFIG = {'learning_rate': .004, 'batch_size': 7, 'patience': None}


def canonical_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def path_for(root, run, revision):
    return root / 'analyses/strict-expert-rules' / run['run_id'] / 'revisions' / f'{revision}.json'


def defaults(run):
    return {key: run[key] for key in CONFIG}


def observe_fit(monkeypatch):
    original = FuzzyTrainer.fit
    calls = []

    def fit(self, *args, **kwargs):
        cfg = self.config
        calls.append((cfg.max_epochs, cfg.learning_rate, cfg.batch_size, cfg.patience,
                      cfg.shuffle, cfg.device, cfg.task_type))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(FuzzyTrainer, 'fit', fit)
    return calls


@pytest.mark.parametrize('transport', ['jobs', 'fine-tune'])
@pytest.mark.parametrize('explicit', [True, False])
def test_effective_config_reaches_real_trainer_and_frozen_receipts(case, monkeypatch, transport, explicit):
    client, root, session, run, url, parent = case
    calls = observe_fit(monkeypatch)
    config = CONFIG if explicit else defaults(run)
    payload = {'revision_id': parent['revision_id'], 'epochs': 2, 'request_id': str(uuid4())}
    if explicit:
        payload['config'] = config
    store = ArtifactStore(root)
    sources = {digest: store._blob(digest).read_bytes() for digest in (
        run['model_artifact_sha256'], run['preprocessing_artifact_sha256'], run['dataset_artifact_sha256'])}
    response = client.post(f'{url}/{transport}', json=payload)
    assert response.status_code == 201, response.text
    effective_payload = {'revision_id': parent['revision_id'], 'epochs': 2, 'config': config}
    if transport == 'jobs':
        job = wait_for_job(client, url, payload['request_id'])
        assert job['status'] == 'succeeded', job
        assert job['request'] == {'run_id': run['run_id'], **effective_payload}
        child = next(item for item in client.get(url).json()['revisions']
                     if item['revision_id'] == job['output']['revision_id'])
        assert child['revision_id'] == str(uuid5(UUID(payload['request_id']), 'expert-revision'))
    else:
        child = response.json()
        with _connect(root) as connection:
            stored = connection.execute('SELECT payload_hash,output_id FROM requests WHERE request_id=?',
                                        (payload['request_id'],)).fetchone()
        assert stored == (canonical_hash(effective_payload), child['revision_id'])
        assert child['revision_id'] == str(uuid5(UUID(payload['request_id']), 'fine-tune'))
        # Lost HTTP/receipt response after durable publication: recover from the exact child.
        with _connect(root) as connection:
            connection.execute('UPDATE requests SET result_json=NULL WHERE request_id=?', (payload['request_id'],))
    assert calls == [(2, config['learning_rate'], config['batch_size'], config['patience'], False, 'cpu', 'regression')]
    assert child['fine_tuning_epochs'] == 2 and child['fine_tuning_config'] == config
    assert {key: child['fine_tuning_summary'][key] for key in config} == config
    assert child['fine_tuning_summary']['epochs_ran'] <= 2
    assert child['rules'] == parent['rules'] and child['parent_revision_id'] == parent['revision_id']
    assert child['preprocessing_sha256'] == parent['preprocessing_sha256']
    assert child['split_identity'] == run['split']['split_identity']
    assert child['source_model_sha256'] == run['model_artifact_sha256']
    assert all(store._blob(digest).read_bytes() == data for digest, data in sources.items())
    bundle = torch.load(store._blob(child['model_sha256']), weights_only=True, map_location='cpu')
    assert bundle['metadata']['fine_tuning_config'] == {'epochs': 2, **config}
    replay = client.post(f'{url}/{transport}', json=payload)
    assert replay.status_code == 201, replay.text
    assert (replay.json()['output']['revision_id'] if transport == 'jobs' else replay.json()['revision_id']) == child['revision_id']
    for field, value in [('learning_rate', .002), ('batch_size', 9), ('patience', 2 if config['patience'] != 2 else 3)]:
        conflict = client.post(f'{url}/{transport}', json={**payload, 'config': {**config, field: value}})
        assert conflict.status_code == 409, conflict.text
    assert len(calls) == 1
    assert len(client.get(url).json()['revisions']) == 2
    package = client.get(f"{url}/packages/{child['revision_id']}")
    assert package.status_code == 200, package.text
    assert verify_expert_package(package.content)['valid']
    assert client.get(url + '/native-rules', params={'revision_id': child['revision_id']}).status_code == 200
    assert client.get(url + '/compare', params={'baseline_id': parent['revision_id'],
                                               'candidate_id': child['revision_id']}).status_code == 200
    assert len(calls) == 1


@pytest.mark.parametrize('transport', ['jobs', 'fine-tune'])
def test_invalid_settings_rejected_before_reservation(case, transport):
    client, root, _, run, url, parent = case
    base = {'revision_id': parent['revision_id'], 'epochs': 1, 'request_id': str(uuid4()), 'config': CONFIG}
    invalid = [
        {'epochs': value} for value in (0, 101, True, 1.5, '2', None)
    ] + [
        {'config': {**CONFIG, key: value}} for key, values in {
            'learning_rate': [0, -1, 1.01, True, '0.01', None],
            'batch_size': [0, 100001, True, 1.5, '7', None],
            'patience': [0, 2001, True, 1.5, '2'],
        }.items() for value in values
    ] + [{'config': {'learning_rate': .004, 'batch_size': 7}},
         {'config': {**CONFIG, 'unknown': 1}}, {'unknown': 1}, {'config': []}]
    for patch in invalid:
        response = client.post(f'{url}/{transport}', json={**base, **patch})
        assert response.status_code == 422, (patch, response.status_code, response.text)
    # Python's JSON parser may accept these; ensure Pydantic rejection produces a
    # real 422 rather than a JSONResponse serialization exception for the input.
    for token in ('1e999', 'NaN', 'Infinity', '-Infinity'):
        content = json.dumps(base).replace('0.004', token)
        response = client.post(f'{url}/{transport}', content=content, headers={'Content-Type': 'application/json'})
        assert response.status_code == 422, response.text
    with _connect(root) as connection:
        assert connection.execute('SELECT count(*) FROM requests WHERE request_id=?', (base['request_id'],)).fetchone() == (0,)
    assert not (root / 'jobs' / f"{base['request_id']}.json").exists()
    assert len(client.get(url).json()['revisions']) == 1


def rewrite_bundle(root, parent, child, update):
    store = ArtifactStore(root)
    bundle = torch.load(store._blob(child['model_sha256']), map_location='cpu', weights_only=True)
    update(bundle['metadata'])
    temporary = root.parent / 'rewritten.pt'
    torch.save(bundle, temporary)
    record = store.ingest_file(temporary, metadata=ArtifactMetadata(
        media_type='application/x-pytorch-model', source_kind='generated',
        original_name='expert-flat-neuro-fuzzy.pt',
        parent_artifacts=[parent['model_sha256'], parent['preprocessing_sha256']],
        producer={'component': 'ruflex.application.strict_expert_rules', 'version': '1'}))
    child['model_sha256'] = record.sha256


@pytest.mark.parametrize('transport', ['jobs', 'fine-tune'])
def test_pre_config_legacy_artifact_and_receipt_recover_without_fit(case, monkeypatch, transport):
    client, root, _, run, url, parent = case
    request = uuid4()
    identifier = uuid5(request, 'expert-revision' if transport == 'jobs' else 'fine-tune')
    # Make an actual native model with the prior contract, then persist its
    # historical metadata shape and epoch-only receipt. No mock model/trainer.
    child = fine_tune_expert(root, UUID(run['run_id']), UUID(parent['revision_id']), 1,
                             output_id=identifier).model_dump(mode='json')
    rewrite_bundle(root, parent, child, lambda metadata: metadata.pop('fine_tuning_config'))
    child.pop('fine_tuning_config')
    path_for(root, run, identifier).write_text(json.dumps(child), encoding='utf-8')
    payload = {'revision_id': parent['revision_id'], 'epochs': 1}
    if transport == 'jobs':
        persist_job(root, Job(job_id=request, kind='expert_fine_tune', status=JobStatus.RUNNING,
                              request={'run_id': run['run_id'], **payload}))
    else:
        with _connect(root) as connection:
            connection.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL,NULL)',
                               (str(request), run['run_id'], 'fine-tune', canonical_hash(payload), str(identifier)))
    calls = observe_fit(monkeypatch)
    response = client.post(f'{url}/{transport}', json={**payload, 'request_id': str(request)})
    assert response.status_code == 201, response.text
    if transport == 'jobs':
        assert response.json()['status'] == 'succeeded' and response.json()['output']['revision_id'] == str(identifier)
    else:
        assert response.json()['revision_id'] == str(identifier)
        assert response.json()['fine_tuning_config'] is None
    assert client.post(f'{url}/{transport}', json={**payload, 'request_id': str(request), 'config': defaults(run)}).status_code == 409
    history = client.get(url)
    assert history.status_code == 200, history.text
    package = client.get(f'{url}/packages/{identifier}')
    assert package.status_code == 200, package.text
    assert verify_expert_package(package.content)['valid']
    assert calls == []
    # The legacy summary must still equal the original run settings.
    child['fine_tuning_summary']['learning_rate'] = .002
    path_for(root, run, identifier).write_text(json.dumps(child), encoding='utf-8')
    assert client.get(url).status_code == 422


@pytest.mark.parametrize('transport', ['jobs', 'fine-tune'])
@pytest.mark.parametrize('mutation', ['summary', 'config_and_summary', 'bundle', 'legacy_downgrade', 'wrong_request', 'valid'])
def test_configuration_binding_during_recovery(case, monkeypatch, transport, mutation):
    client, root, _, run, url, parent = case
    request = uuid4()
    identifier = uuid5(request, 'expert-revision' if transport == 'jobs' else 'fine-tune')
    payload = {'revision_id': parent['revision_id'], 'epochs': 1, 'config': CONFIG}
    from ruflex.domain.strict_expert_rules import ExpertFineTuneConfig
    child = fine_tune_expert(root, UUID(run['run_id']), UUID(parent['revision_id']), 1,
                             config=ExpertFineTuneConfig.model_validate(CONFIG), output_id=identifier).model_dump(mode='json')
    if mutation == 'summary':
        child['fine_tuning_summary']['learning_rate'] = .002
    elif mutation == 'config_and_summary':
        child['fine_tuning_config']['learning_rate'] = child['fine_tuning_summary']['learning_rate'] = .002
    elif mutation == 'bundle':
        rewrite_bundle(root, parent, child, lambda metadata: metadata['fine_tuning_config'].update(batch_size=8))
    elif mutation == 'legacy_downgrade':
        child.pop('fine_tuning_config')
        child['fine_tuning_summary'].update(defaults(run))
    elif mutation == 'wrong_request':
        payload = {**payload, 'config': {**CONFIG, 'learning_rate': .002}}
    path_for(root, run, identifier).write_text(json.dumps(child), encoding='utf-8')
    if transport == 'jobs':
        persist_job(root, Job(job_id=request, kind='expert_fine_tune', status=JobStatus.RUNNING,
                              request={'run_id': run['run_id'], **payload}))
    else:
        with _connect(root) as connection:
            connection.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL,NULL)',
                               (str(request), run['run_id'], 'fine-tune', canonical_hash(payload), str(identifier)))
    calls = observe_fit(monkeypatch)
    response = client.post(f'{url}/{transport}', json={**payload, 'request_id': str(request)})
    if transport == 'jobs':
        assert response.status_code == 201, response.text
        assert response.json()['status'] == ('succeeded' if mutation == 'valid' else 'failed')
        if mutation == 'valid':
            assert response.json()['output']['revision_id'] == str(identifier)
    else:
        assert response.status_code == (201 if mutation == 'valid' else 409), response.text
        if mutation == 'valid':
            assert response.json()['revision_id'] == str(identifier)
    assert calls == []


def test_read_only_reopen_shows_config_and_rejects_training_without_writes(case):
    client, root, session, run, url, parent = case
    payload = {'revision_id': parent['revision_id'], 'epochs': 2,
               'config': {**CONFIG, 'patience': 1}, 'request_id': str(uuid4())}
    response = client.post(url + '/fine-tune', json=payload)
    assert response.status_code == 201, response.text
    child = response.json()
    assert child['fine_tuning_config'] == payload['config']
    assert client.post('/api/projects/close', json={'session_id': session}).status_code == 204
    opened = client.post('/api/projects/open', json={'path': str(root), 'read_only': True})
    assert opened.status_code == 200, opened.text
    readonly = url.replace(session, opened.json()['session_id'])
    def hashes():
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob('*') if p.is_file()}
    before = hashes()
    history = client.get(readonly)
    assert history.status_code == 200, history.text
    assert next(item for item in history.json()['revisions'] if item['revision_id'] == child['revision_id']) == child
    for route in ('jobs', 'fine-tune'):
        response = client.post(f'{readonly}/{route}', json={**payload, 'request_id': str(uuid4())})
        assert response.status_code == 403, response.text
    assert hashes() == before
