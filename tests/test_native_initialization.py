"""S03 real-project contracts at the first optimizer boundary."""
import random
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import torch

from test_expert_root_continuation import original, checked
from test_native_parameter_preview import tree


def test_initialized_first_fit_uses_saved_weights(original, monkeypatch):
    client, root, session, _, _ = original
    route = f'/api/projects/{session}/training/initializations'
    split = checked(client.post('/api/projects/dataset/splits', json={
        'session_id': session, 'family': 'RANDOM', 'split_seed': 42,
        'validation_fraction': .2, 'test_fraction': .2}), 201)
    settings = dict(split_contract_id=split['split_id'], split_seed=42, training_seed=19,
                    normalization='standard', max_rules=4)
    before = tree(root)
    torch_before, python_before, numpy_before = torch.random.get_rng_state(), random.getstate(), np.random.get_state()
    catalog = checked(client.post(route+'/catalog', json=settings), 200)
    slot = next(c for c in catalog['cells'] if c['tensor_key'].endswith('.centers'))
    edits = [dict(tensor_key=slot['tensor_key'], index=slot['index'], expected_before=slot['raw']['bits'], value='0.125')]
    draft = dict(settings=settings, binding=catalog['binding'], edits=edits)
    assert checked(client.post(route+'/preview', json=draft), 200)['changes'][0]['raw_after']['bits'] == '3e000000'
    assert torch.equal(torch_before, torch.random.get_rng_state())
    assert python_before == random.getstate()
    assert numpy_before[0] == np.random.get_state()[0] and np.array_equal(numpy_before[1], np.random.get_state()[1])
    assert numpy_before[2:] == np.random.get_state()[2:]
    assert tree(root) == before
    receipt = checked(client.post(route+'/commit', json=draft), 201)
    assert checked(client.post(route+'/commit', json=draft), 201) == receipt
    from ruflex.application.native_initialization import load_initialization
    from ruanfis.trainer import FuzzyTrainer
    expected = load_initialization(root, receipt['sha256'])[1]['edited']
    fit = FuzzyTrainer.fit
    calls = []

    def spy(self, *args, **kwargs):
        from ruflex.application.native_initialization import tensor_state
        assert tensor_state(self.model) == expected
        calls.append(True)
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(FuzzyTrainer, 'fit', spy)
    from ruflex.application import native_initialization
    import ruanfis
    def no_bootstrap(*args, **kwargs):
        raise AssertionError('Bootstrap repeated after initialization was committed')
    monkeypatch.setattr(native_initialization, 'build_bootstrapped_shallow_model', no_bootstrap)
    monkeypatch.setattr(ruanfis, 'build_bootstrapped_shallow_model', no_bootstrap)

    config = dict(**settings, initialization_artifact_sha256=receipt['sha256'],
                  request_id=str(uuid4()), max_epochs=1)
    job = checked(client.post(route+'/fit', json=config), 202)
    result = wait_job(client, route, job['job_id'])
    assert result['status'] == 'succeeded', result
    assert checked(client.post(route+'/fit', json=config), 202)['job_id'] == job['job_id']
    assert len(calls) == 1
    run = checked(client.get(f"/api/projects/{session}/training/runs/{result['output']['run_id']}"), 200)
    assert run['initialization_artifact_sha256'] == receipt['sha256']
    assert run['initialization_state_sha256'] == receipt['state_sha256']
    assert run['split']['split_identity'] == split['split_identity']
    assert run['split']['test_status'] == 'LOCKED_NOT_EVALUATED'
    assert checked(client.get(f'/api/projects/{session}/integrity'),200)['status'] == 'PASS'
    lineage = checked(client.get(f'/api/projects/{session}/lineage'),200)
    assert any(edge['relation'] == 'initializes' and edge['target'].endswith(run['run_id']) for edge in lineage['edges'])
    assert client.get(f"/api/projects/{session}/training/{run['run_id']}/expert-rules/native-rules").status_code == 200
    from ruflex.application.jobs import JobStatus, load_job, persist_job
    from uuid import UUID
    disk = load_job(root, UUID(job['job_id']))
    disk.status, disk.output = JobStatus.RUNNING, {}
    from ruflex.application.native_initialization_jobs import _key, _running
    from ruflex.application.jobs import _job_io_lock
    with _job_io_lock:
        # Simulate process loss after the real TrainingRun was published but before success was recorded.
        _running.discard(_key(root, UUID(job['job_id'])))
        persist_job(root, disk)
    assert wait_job(client, route, job['job_id'])['output'] == result['output']
    assert checked(client.post(route+'/fit', json=config),202)['status'] == 'succeeded'
    assert checked(client.get(route+'/artifacts/'+receipt['sha256']),200) == receipt
    assert len(calls) == 1



def wait_job(client, route, job_id):
    until = monotonic() + 10
    while monotonic() < until:
        result = checked(client.get(route+'/jobs/'+job_id), 200)
        if result['status'] not in ('running', 'queued'):
            return result
        sleep(.02)
    raise AssertionError('Job not terminal')


def context(original, mode='standard'):
    client, root, session, _, _ = original
    route = f'/api/projects/{session}/training/initializations'
    frozen = checked(client.post('/api/projects/dataset/splits', json={
        'session_id': session, 'family': 'RANDOM', 'split_seed': 42,
        'validation_fraction': .2, 'test_fraction': .2}), 201)
    settings = dict(split_contract_id=frozen['split_id'], split_seed=42, training_seed=19,
                    normalization=mode, max_rules=4)
    catalog = checked(client.post(route+'/catalog', json=settings), 200)
    cell = next(c for c in catalog['cells'] if c['parameter'] == 'width')
    edit = dict(tensor_key=cell['tensor_key'], index=cell['index'],
                expected_before=cell['raw']['bits'], value='0.125')
    return client, root, session, route, frozen, settings, catalog, edit


def test_stale_read_only_noop_and_exact_rounding(original):
    client, root, session, route, _, settings, catalog, edit = context(original)
    assert set(c['parameter'] for c in catalog['cells']) == {'center','width'}
    assert all(c['tensor_key'].startswith('stages.0.blocks.0.block.variables.') for c in catalog['cells'])
    draft = dict(settings=settings, binding=catalog['binding'], edits=[edit])
    before = tree(root)
    assert client.post(route+'/preview',json=dict(draft,edits=[dict(edit,index=[999])])).status_code == 422
    no_op = next(c for c in catalog['cells'] if c['tensor_key']==edit['tensor_key'] and c['index']==edit['index'])
    assert client.post(route+'/commit',json=dict(draft,edits=[dict(edit,value=no_op['raw']['decimal'])])).status_code == 422
    for key, other in [('training_seed', 20), ('max_rules', 5), ('normalization', 'none')]:
        stale = dict(draft, settings=dict(settings, **{key:other}))
        assert client.post(route+'/preview',json=stale).status_code == 409
        assert client.post(route+'/commit',json=stale).status_code == 409
    inexact = dict(draft, edits=[dict(edit,value='0.1')])
    response = client.post(route+'/preview',json=inexact)
    assert response.status_code == 422
    nearest = response.json()['detail']['suggestion']['nearest']
    assert nearest['bits'] == '3dcccccd'
    inexact['edits'][0]['value'] = nearest['decimal']
    assert checked(client.post(route+'/preview',json=inexact),200)['changes'][0]['raw_after']['bits'] == '3dcccccd'
    assert tree(root) == before
    saved = checked(client.post(route+'/commit',json=draft),201)
    assert client.post('/api/projects/close',json={'session_id':session}).status_code == 204
    reopened = checked(client.post('/api/projects/open',json={'path':str(root),'read_only':True}),200)
    route = f"/api/projects/{reopened['session_id']}/training/initializations"
    before = tree(root)
    assert checked(client.get(route+'/artifacts/'+saved['sha256']),200) == saved
    assert client.post(route+'/commit',json=draft).status_code == 403
    assert client.post(route+'/fit',json=dict(settings,request_id=str(uuid4()),initialization_artifact_sha256=saved['sha256'])).status_code == 403
    assert client.post(route+'/preview',json=draft).status_code == 200
    assert tree(root) == before


def test_commit_retry_after_memory_loss_and_stale_dataset(original, monkeypatch):
    from ruflex.application.native_initialization import _catalogs
    client, root, session, route, _, settings, catalog, edit = context(original)
    draft = dict(settings=settings,binding=catalog['binding'],edits=[edit])
    saved = checked(client.post(route+'/commit',json=draft),201)
    digests = tree(root)
    with monkeypatch.context() as patch:
        from ruflex.application import native_initialization
        patch.setattr(native_initialization,'_catalogs',type(_catalogs)())
        assert checked(client.post(route+'/commit',json=draft),201) == saved
    assert tree(root) == digests
    assert client.post(route+'/fit',json=dict(settings,max_rules=1,request_id=str(uuid4()),
        initialization_artifact_sha256=saved['sha256'])).status_code == 409
    checked(client.post('/api/projects/dataset/confirm',json={'session_id':session,'target':'target','task':'regression',
        'csv_text':'x,z,target\n' + ''.join(f'{i},{i%3},{i*2}\n' for i in range(40))}),200)
    before = tree(root)
    assert client.post(route+'/commit',json=draft).status_code in (409,422)
    assert client.post(route+'/fit',json=dict(settings,request_id=str(uuid4()),
        initialization_artifact_sha256=saved['sha256'])).status_code in (409,422)
    assert tree(root) == before


def test_failed_and_cancelled_job_never_publishes_run(original, monkeypatch):
    from threading import Event
    from ruanfis.trainer import FuzzyTrainer
    client, root, session, route, _, settings, catalog, edit = context(original)
    saved = checked(client.post(route+'/commit',json=dict(settings=settings,binding=catalog['binding'],edits=[edit])),201)
    before = set((root/'runs').glob('*.json'))
    active = (root/'runs'/'active-training-run.json').read_bytes()
    real_fit = FuzzyTrainer.fit
    entered, resume, done = Event(), Event(), Event()

    def broken(*args, **kwargs):
        raise RuntimeError('Injected first-fit failure')

    monkeypatch.setattr(FuzzyTrainer,'fit',broken)
    fit = dict(settings,request_id=str(uuid4()),initialization_artifact_sha256=saved['sha256'],max_epochs=2)
    job = checked(client.post(route+'/fit',json=fit),202)
    assert wait_job(client,route,job['job_id'])['status'] == 'failed'
    assert checked(client.post(route+'/fit',json=fit),202)['status'] == 'failed'
    assert client.post(route+'/fit',json=dict(fit,max_epochs=3)).status_code == 409

    def blocked(self,*args,**kwargs):
        entered.set()
        try:
            assert resume.wait(10)
            return real_fit(self,*args,**kwargs)
        finally:
            done.set()

    monkeypatch.setattr(FuzzyTrainer,'fit',blocked)
    fit['request_id'] = str(uuid4())
    job = checked(client.post(route+'/fit',json=fit),202)
    try:
        assert entered.wait(5)
        cancelled = checked(client.post(route+'/jobs/'+job['job_id']+'/cancel',json={}),200)
        assert cancelled['status'] == 'cancelled' and not cancelled['output']
    finally:
        resume.set()
    assert done.wait(5)
    assert wait_job(client,route,job['job_id'])['status'] == 'cancelled'
    assert set((root/'runs').glob('*.json')) == before
    assert (root/'runs'/'active-training-run.json').read_bytes() == active


def test_train_only_preprocessing_axis_and_saved_provenance(original):
    import json
    from ruflex.application.artifacts import ArtifactStore, ArtifactRef
    from ruflex.application.datasets import row_identity
    from ruflex.application.native_initialization import load_initialization
    client, root, _, route, frozen, settings, catalog, edit = context(original, 'minmax')
    receipt = checked(client.post(route+'/commit',json=dict(settings=settings,binding=catalog['binding'],edits=[edit])),201)
    identity, payload = load_initialization(root, receipt['sha256'])
    with ArtifactStore(root).open(ArtifactRef(sha256=identity['preprocessing_sha256'])) as stream:
        preprocessing = json.load(stream)
    assert preprocessing['fit_case_identities'] == sorted(row_identity(identity['dataset_fingerprint'],i)
        for i in frozen['role_source_rows']['train'])
    assert preprocessing['fit_scope'] == 'train_only'
    assert identity['role_hashes'] == frozen['role_identity_hashes']
    assert identity['features'] == preprocessing['feature_columns']
    first = catalog['cells'][0]
    normal = preprocessing['normalization']
    assert first['original_units'] == normal['minimum'][0] + (normal['maximum'][0]-normal['minimum'][0])*float(first['effective']['decimal'])
    before, after = payload['base']['baseline'], payload['edited']
    assert before['buffers'] == after['buffers']
    assert [k for k,v in before['tensors'].items() if after['tensors'][k] != v] == [edit['tensor_key']]
