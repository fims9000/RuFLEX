from pathlib import Path
from threading import Event
import time
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from ruflex.api.main import app


@pytest.fixture
def case(tmp_path):
    client = TestClient(app)
    root = tmp_path / 'expert'
    response = client.post('/api/projects', json={'path': str(root), 'name': 'Expert workflow'})
    assert response.status_code == 201, response.text
    session = response.json()['session_id']
    csv = 'x,z,target\n' + ''.join(f'{i/40},{i%5},{i/80}\n' for i in range(40))
    assert client.post('/api/projects/dataset/confirm', json={
        'session_id': session, 'csv_text': csv, 'target': 'target', 'task': 'regression'}).status_code == 200
    response = client.post('/api/projects/training/run', json={
        'session_id': session, 'model_kind': 'flat_neuro_fuzzy', 'max_epochs': 2, 'seed': 42})
    assert response.status_code == 201, response.text
    run = response.json()
    url = f"/api/projects/{session}/training/{run['run_id']}/expert-rules"
    payload = {'request_id': str(uuid4()), 'rules': [
        {'feature': 'x', 'operator': '>', 'threshold': .7, 'bound': 'lower', 'value': 1.}]}
    response = client.post(url, json=payload)
    assert response.status_code == 201, response.text
    revision = response.json()
    assert client.post(url, json=payload).json() == revision
    assert len(client.get(url).json()['revisions']) == 1
    changed = {**payload, 'rules': [{**payload['rules'][0], 'value': 2.}]}
    assert client.post(url, json=changed).status_code == 409
    return client, root, session, run, url, revision


def wait_for_job(client, url, identifier):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        response = client.get(f'{url}/jobs/{identifier}')
        assert response.status_code == 200, response.text
        result = response.json()
        if result['status'] not in {'queued', 'running'}:
            return result
        time.sleep(.03)
    pytest.fail('Expert job did not finish')


def test_durable_job_replays_without_duplicate_training(case):
    client, root, session, run, url, revision = case
    payload = {'revision_id': revision['revision_id'], 'epochs': 2, 'request_id': str(uuid4())}
    response = client.post(url + '/jobs', json=payload)
    assert response.status_code == 201, response.text
    job = wait_for_job(client, url, payload['request_id'])
    assert job['status'] == 'succeeded', job
    assert client.post(url + '/jobs', json=payload).json()['output'] == job['output']
    assert client.post(url + '/jobs', json={**payload, 'epochs': 3}).status_code == 409
    history = client.get(url).json()
    assert len(history['revisions']) == 2
    tuned = next(item for item in history['revisions'] if item['revision_id'] == job['output']['revision_id'])
    assert tuned['rules'] == revision['rules']
    assert tuned['fine_tuning_summary']['epochs_ran'] <= 2
    assert tuned['fine_tuning_summary']['best_epoch'] >= 1


def test_cancel_during_native_fit_prevents_child_publication(case, monkeypatch):
    from ruflex.application.strict_expert_rules import FuzzyTrainer
    client, root, session, run, url, revision = case
    entered, release = Event(), Event()
    original = FuzzyTrainer.fit
    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(FuzzyTrainer, 'fit', delayed)
    payload = {'revision_id': revision['revision_id'], 'epochs': 1, 'request_id': str(uuid4())}
    try:
        assert client.post(url + '/jobs', json=payload).status_code == 201
        assert entered.wait(5)
        response = client.post(f"{url}/jobs/{payload['request_id']}/cancel", json={})
        assert response.status_code == 200, response.text
    finally:
        release.set()
    job = wait_for_job(client, url, payload['request_id'])
    assert job['status'] == 'cancelled', job
    assert len(client.get(url).json()['revisions']) == 1


def test_interrupted_running_job_is_not_retrained(case):
    from ruflex.application.jobs import JobStatus, persist_job
    from ruflex.application.evidence_jobs import _new_job
    client, root, session, run, url, revision = case
    job = _new_job('expert_fine_tune', status=JobStatus.RUNNING,
                   request={'run_id': run['run_id'], 'revision_id': revision['revision_id'], 'epochs': 1})
    persist_job(root, job)
    response = client.get(f'{url}/jobs/{job.job_id}')
    assert response.json()['status'] == 'failed'
    assert client.post(f'{url}/jobs/{job.job_id}/resume', json={}).json()['status'] == 'failed'
    assert len(client.get(url).json()['revisions']) == 1


def test_interrupted_job_does_not_recover_unrelated_output(case):
    from uuid import uuid5
    from ruflex.application.jobs import Job, JobStatus, persist_job, load_job
    from ruflex.application.strict_expert_rules import save_expert_bounds
    from ruflex.domain.strict_expert_rules import ExpertBound
    client, root, session, run, url, revision = case
    job = Job(kind='expert_fine_tune', status=JobStatus.RUNNING,
              request={'run_id': run['run_id'], 'revision_id': revision['revision_id'], 'epochs': 1})
    persist_job(root, job)
    # A legitimate bounds-only revision is not a fine-tune receipt, even with
    # the deterministic output ID and correct parent.
    reserved = uuid5(job.job_id, 'expert-revision')
    save_expert_bounds(root, UUID(run['run_id']),
        tuple(ExpertBound.model_validate(rule) for rule in revision['rules']),
        UUID(revision['revision_id']), output_id=reserved)
    before = load_job(root, job.job_id)
    response = client.get(f'{url}/jobs/{job.job_id}')
    assert response.status_code == 200, response.text
    assert response.json()['status'] == 'failed'
    assert client.post(f'{url}/jobs/{job.job_id}/resume', json={}).json()['status'] == 'failed'
    assert load_job(root, job.job_id) == before


def test_csv_and_validation_preserve_dataset_and_bind_rows(case):
    import csv
    import io
    import hashlib
    import json
    from ruflex.application.expert_batches import load_expert_batch
    client, root, session, run, url, revision = case
    contract = root / 'data' / 'dataset-contract.json'
    before = contract.read_bytes()
    payload = {'revision_id': revision['revision_id'], 'request_id': str(uuid4()),
               'csv_text': 'z,x\n2,0.7\n2,0.7000000000000001\n2,0.8\n'}
    response = client.post(url + '/batches', json=payload)
    assert response.status_code == 201, response.text
    batch = response.json()
    assert client.post(url + '/batches', json=payload).json() == batch
    assert batch['matched_rule_ids'][0] == []
    assert batch['final_predictions'][1:] == [1., 1.]
    assert contract.read_bytes() == before
    assert len(client.get(url).json()['predictions']) == 0
    output = client.get(f"{url}/batches/{batch['batch_id']}/csv")
    assert output.status_code == 200
    exported = list(csv.DictReader(io.StringIO(output.text)))
    assert [float(row['final_prediction']) for row in exported] == batch['final_predictions']
    for text in ['x,z\n0.8,NaN\n', 'x,x\n0.8,2\n', 'x,z,extra\n0.8,2,3\n',
                 'x,z\n0.8\n', 'x,z\n', 'x,z\n0.8,\n']:
        response = client.post(url + '/batches', json={**payload, 'request_id': str(uuid4()), 'csv_text': text})
        assert response.status_code == 422, response.text
    assert len(client.get(url + '/batches').json()) == 1
    assert contract.read_bytes() == before

    response = client.post(url + '/validation', json={'revision_id': revision['revision_id']})
    assert response.status_code == 201, response.text
    evaluation = response.json()
    assert evaluation['kind'] == 'validation'
    assert len(evaluation['inputs']) == run['split']['validation_count']
    assert evaluation['split_identity'] == run['split']['split_identity']
    import numpy as np
    errors = np.array(evaluation['targets']) - np.array(evaluation['final_predictions'])
    assert evaluation['final_metrics']['mae'] == pytest.approx(float(np.mean(np.abs(errors))))
    assert contract.read_bytes() == before
    assert not list((root / 'analyses' / 'final-tests').glob('*.json'))
    directory = root / 'analyses' / 'strict-expert-rules' / run['run_id'] / 'batches'
    path = directory / f"{evaluation['batch_id']}.json"
    tampered = {**evaluation, 'case_ids': list(reversed(evaluation['case_ids']))}
    path.write_text(json.dumps(tampered), encoding='utf-8')
    with pytest.raises(ValueError, match='original VALIDATION'):
        load_expert_batch(root, UUID(run['run_id']), UUID(evaluation['batch_id']))


def test_transport_package_checks_bindings_without_deserializing_models(case, monkeypatch):
    import base64
    import io
    import json
    import zipfile
    import hashlib
    from ruflex.application.expert_package import verify_expert_package
    import torch
    client, root, session, run, url, revision = case
    def forbid(*args, **kwargs):
        pytest.fail('Package verifier must never deserialize model bytes')
    monkeypatch.setattr(torch, 'load', forbid)
    response = client.get(url + '/packages/' + revision['revision_id'])
    assert response.status_code == 200, response.text
    raw = response.content
    result = verify_expert_package(raw)
    assert result['valid']
    assert not result['training_data_included']
    assert not result['fine_tuning_available']
    assert result['sha256'] == hashlib.sha256(raw).hexdigest()
    verified = client.post(f'/api/projects/{session}/expert-rules/verify-package', json={
        'zip_base64': base64.b64encode(raw).decode()})
    assert verified.status_code == 200, verified.text
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    for mutation in ['missing', 'tampered', 'traversal', 'wrong_revision', 'wrong_blob', 'nonfinite_exponent']:
        changed = dict(files)
        blob = next(name for name in files if name.startswith('blobs/'))
        if mutation == 'missing':
            del changed[blob]
        elif mutation == 'tampered':
            changed[blob] += b'corrupted'
        elif mutation == 'traversal':
            changed['../escape.txt'] = b'unsafe'
        elif mutation == 'wrong_revision':
            manifest = json.loads(changed['manifest.json'])
            manifest['revision_id'] = str(uuid4())
            changed['manifest.json'] = json.dumps(manifest).encode()
        elif mutation == 'nonfinite_exponent':
            changed['manifest.json'] = changed['manifest.json'].rstrip()[:-1] + b',"extra":1e999}'
        else:
            manifest = json.loads(changed['manifest.json'])
            changed[blob] = b'altered'
            manifest['entries'][blob] = {'sha256': hashlib.sha256(changed[blob]).hexdigest(), 'size_bytes': len(changed[blob])}
            changed['manifest.json'] = json.dumps(manifest).encode()
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w') as archive:
            for name, content in changed.items():
                archive.writestr(name, content)
        with pytest.raises(ValueError):
            verify_expert_package(output.getvalue())


def test_saved_validation_uses_original_artifact_after_dataset_switch(case):
    client, root, session, run, url, revision = case
    response = client.post(url + '/validation', json={'revision_id': revision['revision_id']})
    assert response.status_code == 201, response.text
    original = response.json()
    changed_csv = 'x,z,target\n' + ''.join(f'{i/20},{i%3},{i/60}\n' for i in range(40))
    response = client.post('/api/projects/dataset/confirm', json={
        'session_id': session, 'csv_text': changed_csv, 'target': 'target', 'task': 'regression'})
    assert response.status_code == 200, response.text
    history = client.get(url + '/batches')
    assert history.status_code == 200, history.text
    assert history.json() == [original]
    response = client.post(url + '/validation', json={'revision_id': revision['revision_id']})
    assert response.status_code == 422


def test_receipt_recovers_publication_before_failed_commit(case):
    from ruflex.application.expert_requests import execute_expert_request
    from ruflex.application.strict_expert_rules import save_expert_bounds
    from ruflex.domain.strict_expert_rules import ExpertModelRevision, ExpertBound
    client, root, session, run, url, revision = case
    request = uuid4()
    rules = tuple(ExpertBound.model_validate(rule) for rule in revision['rules'])
    calls = []
    def publish_then_lose_receipt(output):
        calls.append(output)
        save_expert_bounds(root, UUID(run['run_id']), rules, UUID(revision['revision_id']), output_id=output)
        raise RuntimeError('receipt commit lost after object publication')
    with pytest.raises(RuntimeError):
        execute_expert_request(root, UUID(run['run_id']), request, 'save', {}, ExpertModelRevision, publish_then_lose_receipt)
    result = execute_expert_request(root, UUID(run['run_id']), request, 'save', {}, ExpertModelRevision, publish_then_lose_receipt)
    assert result.revision_id == calls[0]
    assert len(calls) == 1


def test_native_rules_match_exact_selected_artifact_and_are_read_only(case):
    import hashlib
    import json
    from ruflex.application.strict_expert_rules import _source, _load_model
    client, root, session, run, url, revision = case
    def snapshot():
        return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob('*') if path.is_file()}
    before = snapshot()
    response = client.get(url + '/native-rules', params={'revision_id': revision['revision_id']})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['model_sha256'] == revision['model_sha256']
    assert result['revision_id'] == revision['revision_id']
    assert result['editable'] is False
    assert result['rules_sha256'] == hashlib.sha256(json.dumps(
        result['layers'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert snapshot() == before
    model = _load_model(root, _source(root, UUID(run['run_id'])), result['model_sha256'])
    decision = next(layer for layer in result['layers'] if layer['address'] == 'decision_layer')
    assert decision['rules'][0]['parameters']['decision_layer.rule_weights[0]'] == model.backend_model.decision_layer.rule_weights[0].detach().cpu().tolist()
    assert decision['variables'][0]['effective_parameters']['spreads'] == model.backend_model.decision_layer.variables[0].membership.spreads.detach().cpu().tolist()
    original = client.get(url + '/native-rules').json()
    assert original['revision_id'] is None
    assert original['layers'] == result['layers']
    unchanged = client.get(url + '/native-parameter-changes/' + revision['revision_id'])
    assert unchanged.status_code == 200, unchanged.text
    assert unchanged.json()['changes'] == []
    tuned = client.post(url + '/fine-tune', json={'revision_id': revision['revision_id'], 'epochs': 1})
    assert tuned.status_code == 201, tuned.text
    after = client.get(url + '/native-rules', params={'revision_id': tuned.json()['revision_id']})
    assert after.status_code == 200, after.text
    assert after.json()['model_sha256'] == tuned.json()['model_sha256']
    assert after.json()['layers'][0]['rules'][0]['rule_id'] != result['layers'][0]['rules'][0]['rule_id']
    comparison = client.get(url + '/native-parameter-changes/' + tuned.json()['revision_id'])
    assert comparison.status_code == 200, comparison.text
    delta = comparison.json()
    assert delta['parent_revision_id'] == revision['revision_id']
    assert delta['parent_model_sha256'] == result['model_sha256']
    assert delta['model_sha256'] == after.json()['model_sha256']
    assert delta['changes']
    def parameters(snapshot):
        return {key: value for layer in snapshot['layers']
                for item in layer['rules'] + layer['variables']
                for key, value in item['parameters'].items()}
    before_params, after_params = parameters(result), parameters(after.json())
    assert {entry['address']: (entry['before'], entry['after']) for entry in delta['changes']} == {
        key: (before_params[key], value) for key, value in after_params.items()
        if before_params[key] != value}


def test_native_rules_reject_missing_foreign_and_corrupt_bindings(case):
    import hashlib
    import json
    from ruflex.application.artifacts import ArtifactStore
    client, root, session, run, url, revision = case
    native = url + '/native-rules'
    def tree():
        return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob('*') if path.is_file()}
    before = tree()
    assert client.get(native, params={'revision_id': str(uuid4())}).status_code == 404
    assert tree() == before
    path = root / 'analyses/strict-expert-rules' / run['run_id'] / 'revisions' / f"{revision['revision_id']}.json"
    original = path.read_bytes()
    for field, value in [('source_run_id', str(uuid4())), ('preprocessing_sha256', '0' * 64),
                         ('revision_id', str(uuid4()))]:
        path.write_text(json.dumps({**json.loads(original), field: value}), encoding='utf-8')
        before = tree()
        assert client.get(native, params={'revision_id': revision['revision_id']}).status_code == 422
        assert tree() == before
    path.write_bytes(original)
    for digest in [revision['model_sha256'], revision['preprocessing_sha256']]:
        blob = ArtifactStore(root)._blob(digest)
        original = blob.read_bytes()
        try:
            blob.write_bytes(original + b'corrupted')
            before = tree()
            assert client.get(native, params={'revision_id': revision['revision_id']}).status_code == 422
            assert tree() == before
        finally:
            blob.write_bytes(original)


def test_native_parameter_comparison_retains_signed_zero_and_rejects_structure_drift(monkeypatch):
    import json
    from types import SimpleNamespace
    from ruflex.application import native_rule_inspection as inspection
    run_id, parent_id, revision_id = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(inspection, '_source', lambda *a: object())
    monkeypatch.setattr(inspection, '_revision', lambda *a: SimpleNamespace(parent_revision_id=parent_id))
    address = 'decision_layer.rule_weights[0]'
    def snapshot(value, dtype='torch.float32'):
        return {'model_sha256': 'a' * 64, 'schema_version': 1, 'source_run_id': str(run_id),
                'preprocessing_sha256': 'b' * 64, 'structure_sha256': 'c' * 64,
                'feature_columns': ['x'], 'layers': [{'variables': [], 'rules': [{
            'parameters': {address: [value]}, 'parameter_metadata': {address: {'dtype': dtype, 'shape': [1]}}}]}]}
    before = snapshot(-0.0)
    after = snapshot(0.0)
    monkeypatch.setattr(inspection, 'inspect_native_rules', lambda _root, _run, selected: before if selected == parent_id else after)
    changes = inspection.compare_native_parameters(Path('.'), run_id, revision_id)['changes']
    assert len(changes) == 1
    assert json.dumps(changes[0]['before']) == '[-0.0]'
    assert json.dumps(changes[0]['after']) == '[0.0]'
    after = snapshot(-0.0, 'torch.float64')
    with pytest.raises(ValueError, match='structures do not align'):
        inspection.compare_native_parameters(Path('.'), run_id, revision_id)


def test_expert_lineage_uses_exact_revision_and_batch_bindings(case):
    client, root, session, run, url, revision = case
    response = client.post(url + '/batches', json={'revision_id': revision['revision_id'], 'csv_text': 'x,z\n0.8,2\n'})
    assert response.status_code == 201, response.text
    batch = response.json()
    graph = client.get(f'/api/projects/{session}/lineage')
    assert graph.status_code == 200, graph.text
    nodes = {node['id']: node for node in graph.json()['nodes']}
    rev = nodes['expert-revision:' + revision['revision_id']]
    saved = nodes['expert-batch:' + batch['batch_id']]
    assert rev['bindings'] == {'run_id': run['run_id'], 'revision_id': revision['revision_id']}
    assert saved['bindings']['revision_id'] == revision['revision_id']
    assert saved['bindings']['batch_id'] == batch['batch_id']
    assert any(edge['source'] == rev['id'] and edge['target'] == saved['id']
               for edge in graph.json()['edges'])
    # Invalid saved evidence is diagnosed by project integrity and is never
    # shown as an authoritative, valid lineage object.
    path = root / 'analyses/strict-expert-rules' / run['run_id'] / 'batches' / f"{batch['batch_id']}.json"
    path.write_text('{broken', encoding='utf-8')
    graph = client.get(f'/api/projects/{session}/lineage').json()
    assert not any(node['id'] == saved['id'] for node in graph['nodes'])


@pytest.mark.parametrize('transport', ['job', 'sqlite'])
@pytest.mark.parametrize('mutation', ['original_model', 'wrong_artifact_parent', 'foreign_bundle_rules',
                                      'foreign_bundle_run', 'foreign_bundle_parent', 'foreign_bundle_split', 'valid'])
def test_fine_tune_recovery_rejects_misbound_artifact(case, transport, mutation):
    """Real local models, actual persisted receipt, no replacement runtime."""
    import json
    import hashlib
    from uuid import uuid5
    import torch
    from ruflex.application.jobs import Job, JobStatus, persist_job
    from ruflex.application.artifacts import ArtifactStore, ArtifactMetadata
    client, root, session, run, url, parent = case
    request_id = uuid4()
    payload = {'revision_id': parent['revision_id'], 'epochs': 1}
    if transport == 'job':
        job = Job(job_id=request_id, kind='expert_fine_tune', status=JobStatus.RUNNING,
                  request={'run_id': run['run_id'], **payload})
        persist_job(root, job)
        reserved = uuid5(request_id, 'expert-revision')
    else:
        from ruflex.application.expert_requests import _connect
        reserved = uuid5(request_id, 'fine-tune')
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        with _connect(root) as connection:
            connection.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL,NULL)',
                               (str(request_id), run['run_id'], 'fine-tune', digest, str(reserved)))
    result = client.post(url + '/fine-tune', json=payload)
    assert result.status_code == 201, result.text
    child = result.json()
    path = root / 'analyses/strict-expert-rules' / run['run_id'] / 'revisions' / f"{child['revision_id']}.json"
    path.unlink()
    child['revision_id'] = str(reserved)
    store = ArtifactStore(root)
    if mutation == 'original_model':
        child['model_sha256'] = parent['model_sha256']
    elif mutation == 'wrong_artifact_parent':
        record_path = store._record(child['model_sha256'])
        record = json.loads(record_path.read_bytes())
        record['parent_artifacts'] = [run['dataset_artifact_sha256'], parent['preprocessing_sha256']]
        record_path.write_text(json.dumps(record), encoding='utf-8')
    elif mutation != 'valid':
        bundle = torch.load(store._blob(child['model_sha256']), weights_only=True)
        if mutation == 'foreign_bundle_rules':
            bundle['metadata']['expert_rules'][0]['rule_id'] = str(uuid4())
        elif mutation == 'foreign_bundle_run':
            bundle['metadata']['source_run_id'] = str(uuid4())
        elif mutation == 'foreign_bundle_parent':
            bundle['metadata']['parent_revision_id'] = str(uuid4())
        else:
            bundle['metadata']['split_identity'] = '0' * 64
        forged = root.parent / 'forged.pt'
        torch.save(bundle, forged)
        record = store.ingest_file(forged, metadata=ArtifactMetadata(
            media_type='application/x-pytorch-model', source_kind='generated',
            original_name='expert-flat-neuro-fuzzy.pt',
            parent_artifacts=[parent['model_sha256'], parent['preprocessing_sha256']],
            producer={'component': 'ruflex.application.strict_expert_rules', 'version': '1'}))
        child['model_sha256'] = record.sha256
    path.with_name(f'{reserved}.json').write_text(json.dumps(child), encoding='utf-8')
    if transport == 'job':
        response = client.get(f'{url}/jobs/{request_id}')
        assert response.status_code == 200, response.text
        assert response.json()['status'] == ('succeeded' if mutation == 'valid' else 'failed')
        if mutation == 'valid':
            assert response.json()['output']['revision_id'] == str(reserved)
    else:
        response = client.post(url + '/fine-tune', json={**payload, 'request_id': str(request_id)})
        assert response.status_code == (201 if mutation == 'valid' else 409), response.text
        if mutation == 'valid':
            assert response.json()['revision_id'] == str(reserved)
            assert client.post(url + '/fine-tune', json={**payload, 'request_id': str(request_id)}).json() == response.json()
    assert len(list(path.parent.glob('*.json'))) == 2


def test_native_membership_metadata_and_no_silent_dtype_cast(case):
    import json
    import torch
    from ruflex.application.artifacts import ArtifactStore, ArtifactMetadata
    client, root, session, run, url, parent = case
    native = url + '/native-rules'
    response = client.get(native, params={'revision_id': parent['revision_id']})
    assert response.status_code == 200, response.text
    result = response.json()
    variables = [v for layer in result['layers'] for v in layer['variables']]
    assert variables and all(set(v['parameter_metadata']) == set(v['parameters']) for v in variables)
    assert all(meta['dtype'] == 'torch.float32' for v in variables for meta in v['parameter_metadata'].values())
    tuned = client.post(url + '/fine-tune', json={'revision_id': parent['revision_id'], 'epochs': 1})
    assert tuned.status_code == 201, tuned.text
    child = tuned.json()
    store = ArtifactStore(root)
    checkpoint = torch.load(store._blob(child['model_sha256']), weights_only=True)
    key = next(k for k in checkpoint['state_dict'] if k.endswith('membership.centers'))
    checkpoint['state_dict'][key] = checkpoint['state_dict'][key].double()
    forged = root.parent / 'dtype.pt'
    torch.save(checkpoint, forged)
    ref = store.ingest_file(forged, metadata=ArtifactMetadata(
        media_type='application/x-pytorch-model', source_kind='generated',
        original_name='expert-flat-neuro-fuzzy.pt',
        parent_artifacts=[parent['model_sha256'], parent['preprocessing_sha256']],
        producer={'component': 'ruflex.application.strict_expert_rules', 'version': '1'}))
    child['model_sha256'] = ref.sha256
    path = root / 'analyses/strict-expert-rules' / run['run_id'] / 'revisions' / f"{child['revision_id']}.json"
    path.write_text(json.dumps(child), encoding='utf-8')
    # The unmodified inference loader reproduces the previous inspector's
    # silent cast. Exact inspection must reject rather than describe it as
    # the original checkpoint dtype.
    from ruflex.application.strict_expert_rules import _source, _load_model
    ordinary = _load_model(root, _source(root, UUID(run['run_id'])), ref.sha256)
    assert checkpoint['state_dict'][key].dtype == torch.float64
    assert ordinary.backend_model.state_dict()[key].dtype == torch.float32
    response = client.get(url + '/native-parameter-changes/' + child['revision_id'])
    assert response.status_code == 422, response.text
    assert 'dtype' in response.text
    response = client.get(native, params={'revision_id': child['revision_id']})
    assert response.status_code == 422, response.text


def test_native_membership_compare_rejects_metadata_difference(monkeypatch):
    from types import SimpleNamespace
    from ruflex.application import native_rule_inspection as inspection
    run_id, parent_id, revision_id = uuid4(), uuid4(), uuid4()
    monkeypatch.setattr(inspection, '_source', lambda *a: object())
    monkeypatch.setattr(inspection, '_revision', lambda *a: SimpleNamespace(parent_revision_id=parent_id))
    address = 'decision_layer.variables.0.membership.centers'
    def snapshot(dtype, shape):
        return {'model_sha256': 'a' * 64, 'schema_version': 1, 'source_run_id': str(run_id),
                'preprocessing_sha256': 'b' * 64, 'structure_sha256': 'c' * 64,
                'feature_columns': ['x'], 'layers': [{'rules': [], 'variables': [{
            'parameters': {address: [0.0]}, 'parameter_metadata': {address: {'dtype': dtype, 'shape': shape}}}]}]}
    before = snapshot('torch.float32', [1])
    after = snapshot('torch.float64', [1])
    monkeypatch.setattr(inspection, 'inspect_native_rules', lambda _root, _run, selected: before if selected == parent_id else after)
    with pytest.raises(ValueError, match='structures do not align'):
        inspection.compare_native_parameters(Path('.'), run_id, revision_id)
    after = snapshot('torch.float32', [1, 1])
    with pytest.raises(ValueError, match='structures do not align'):
        inspection.compare_native_parameters(Path('.'), run_id, revision_id)


def test_native_snapshot_closed_and_read_only_sessions(case):
    import hashlib
    client, root, session, run, url, revision = case
    params = {'revision_id': revision['revision_id']}
    original = client.get(url + '/native-rules', params=params)
    assert original.status_code == 200
    assert client.post('/api/projects/close', json={'session_id': session}).status_code == 204
    assert client.get(url + '/native-rules', params=params).status_code == 404
    opened = client.post('/api/projects/open', json={'path': str(root), 'read_only': True})
    assert opened.status_code == 200 and opened.json()['read_only']
    readonly = url.replace(session, opened.json()['session_id'])
    def tree():
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in root.rglob('*') if p.is_file()}
    before = tree()
    assert client.get(readonly + '/native-rules', params=params).content == original.content
    assert client.get(readonly + '/native-parameter-changes/' + revision['revision_id']).json()['changes'] == []
    assert client.post(readonly + '/fine-tune', json={'revision_id': revision['revision_id'], 'epochs': 1}).status_code == 403
    assert tree() == before


@pytest.mark.parametrize('location', ['manifest', 'run', 'revision', 'preprocessing'])
@pytest.mark.parametrize('malformed', ['overflow', 'duplicate', 'deep'])
def test_package_rejects_nested_invalid_json_even_with_correct_hashes(case, location, malformed):
    import base64
    import hashlib
    import io
    import json
    import zipfile
    client, root, session, run, url, revision = case
    response = client.get(url + '/packages/' + revision['revision_id'])
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries.pop('manifest.json'))
    invalid = {'overflow': b'{"x":[1e999]}', 'duplicate': b'{"x":{"a":1,"a":2}}',
               'deep': b'[' * 66 + b'0' + b']' * 66}[malformed]
    def inject(data):
        return data.rstrip()[:-1] + b',"nested_test":' + invalid + b'}'
    if location == 'manifest':
        manifest_bytes = inject(json.dumps(manifest).encode())
    else:
        old_sha = run['preprocessing_artifact_sha256']
        if location == 'preprocessing':
            content = inject(entries.pop('blobs/' + old_sha))
            new_sha = hashlib.sha256(content).hexdigest()
            entries['blobs/' + new_sha] = content
            for name in list(entries):
                if name == 'run.json' or name.startswith('revisions/'):
                    entries[name] = entries[name].replace(old_sha.encode(), new_sha.encode())
        else:
            name = 'run.json' if location == 'run' else f"revisions/{revision['revision_id']}.json"
            entries[name] = inject(entries[name])
        manifest['entries'] = {name: {'sha256': hashlib.sha256(content).hexdigest(), 'size_bytes': len(content)}
                               for name, content in entries.items()}
        manifest_bytes = json.dumps(manifest).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as archive:
        archive.writestr('manifest.json', manifest_bytes)
        for name, content in entries.items():
            archive.writestr(name, content)
    response = client.post(f'/api/projects/{session}/expert-rules/verify-package', json={
        'zip_base64': base64.b64encode(out.getvalue()).decode()})
    assert response.status_code == 422, response.text
    assert {'overflow': 'non-finite', 'duplicate': 'duplicate keys', 'deep': 'nesting limit'}[malformed] in response.text


def test_package_accepts_finite_binary64_limit():
    from ruflex.application.expert_package import _json
    import sys
    assert _json(b'{"nested":[1.7976931348623157e308,-1.7976931348623157e308]}')['nested'] == [sys.float_info.max, -sys.float_info.max]
