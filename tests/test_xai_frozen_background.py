"""Causal regressions on disposable synthetic runs; no historical experiments."""
import hashlib
import json
import time
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
import pytest

from ruflex.application.artifacts import ArtifactRef, ArtifactStore
from ruflex.application.datasets import (
    build_dataset_contract, create_split_contract, inspect_dataset, persist_dataset_bytes,
    persist_dataset_contract, row_identity, run_data_audit,
)
from ruflex.application.evidence import _training_background_normalized
from ruflex.application.runtime_training import train_with_adapter
from ruflex.data.datasets import TabularDataset
from ruflex.runtime import builtin_runtime_registry


def make_run(root, *, family='GROUP', mode='minmax', categorical=False, model_kind='linear_regression'):
    frame = pd.DataFrame({'group_id': [f'g{i//3}' for i in range(60)], 'x': np.arange(60, dtype=float), 'target': np.arange(60, dtype=float)*2+1})
    ids = ['group_id']
    if family == 'TEMPORAL':
        frame['time_id'] = np.arange(60)
        ids.append('time_id')
    if categorical:
        frame['x'] = frame['x'].mask(frame.index % 11 == 0)
        frame['category'] = pd.Series(['a', 'b', 'c'] * 20).mask(frame.index % 7 == 0)
        if family == 'GROUP':
            frame.loc[frame.index < 9, 'category'] = 'test_only'  # exact GROUP seed 13
    source = persist_dataset_bytes(root, frame.to_csv(index=False).encode())
    profile = inspect_dataset(frame, source_artifact_sha256=source.sha256)
    contract = build_dataset_contract(profile, target='target', task='regression', id_columns=ids)
    persist_dataset_contract(root, contract, run_data_audit(contract, frame), profile)
    kwargs = {'group_column': 'group_id'} if family == 'GROUP' else {'time_column': 'time_id'} if family == 'TEMPORAL' else {}
    split = create_split_contract(root, family=family, split_seed=13, **kwargs) if family else None
    run = train_with_adapter(root, registry=builtin_runtime_registry(), adapter_key={'linear_regression': 'native_linear', 'flat_neuro_fuzzy': 'native_flat_neuro_fuzzy', 'decision_tree': 'native_decision_tree'}[model_kind], model_kind=model_kind, split_seed=13, training_seed=31, split_contract_id=str(split.split_id) if split else None, parameters={'normalization': mode, 'max_epochs': 2, 'max_rules': 4, 'batch_size': 16, 'learning_rate': 0.05})
    return frame, split, run


def independent_values(root, frame, run, rows):
    # Independent arithmetic, not the production NormalizationArtifact or helper.
    with ArtifactStore(root).open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as handle:
        artifact = json.load(handle)
    raw = []
    for row in rows:
        values = []
        for col in run.feature_columns:
            value = frame.loc[row, col]
            if pd.isna(value):
                value = artifact['imputation_values'][col]
            if col in artifact['categorical_encoding']['columns']:
                value = artifact['categorical_encoding']['categories'][col].get(str(value), -1.0)
            values.append(float(value))
        raw.append(values)
    matrix = np.array(raw, dtype=float)
    norm = artifact['normalization']
    if norm['mode'] == 'standard':
        scale = np.array(norm['scale'])
        matrix = (matrix - norm['center']) / np.where(scale == 0, 1, scale)
    elif norm['mode'] == 'minmax':
        span = np.array(norm['maximum']) - norm['minimum']
        matrix = (matrix - norm['minimum']) / np.where(span == 0, 1, span)
    return matrix


def test_exact_orchestrator_reproduction(tmp_path, monkeypatch):
    frame, split, run = make_run(tmp_path)
    calls = []
    original = TabularDataset.split
    def spy(self, config, *args, **kwargs):
        result = original(self, config, *args, **kwargs)
        calls.append({'rows': result.train_indices.tolist(), 'mode': config.normalization.value, 'materialize_test': kwargs.get('materialize_test', True)})
        return result
    monkeypatch.setattr(TabularDataset, 'split', spy)
    actual = _training_background_normalized(tmp_path, run, maximum=64)
    expected = independent_values(tmp_path, frame, run, sorted(split.role_source_rows['train']))
    print('EXACT_BACKGROUND_JSON=' + json.dumps({'split_calls': calls, 'frozen_train_rows': sorted(split.role_source_rows['train']), 'validation_rows': split.role_source_rows['validation'], 'test_rows': split.role_source_rows['test'], 'expected': expected.tolist(), 'actual': actual.tolist(), 'test_status': run.split.test_status, 'max_abs_error': float(np.max(np.abs(actual-expected))) if actual.shape==expected.shape else None}))
    assert not calls, 'XAI must never re-split or fit preprocessing'
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize('family', ['RANDOM', 'GROUP', 'TEMPORAL'])
@pytest.mark.parametrize('mode', ['standard', 'minmax', 'none'])
def test_background_roles_and_exact_values(tmp_path, monkeypatch, family, mode):
    from ruflex.data.datasets import NormalizationArtifact
    frame, split, run = make_run(tmp_path, family=family, mode=mode, categorical=True)
    train = sorted(split.role_source_rows['train'])
    seen = []
    original = NormalizationArtifact.transform_frame
    def observe(self, selected):
        seen.append(list(selected.index))
        assert set(selected.index) <= set(train)
        return original(self, selected)
    monkeypatch.setattr(NormalizationArtifact, 'transform_frame', observe)
    monkeypatch.setattr(TabularDataset, 'split', lambda *_a, **_k: pytest.fail('XAI attempted new split/fit'))
    for maximum in (64, 8):
        binding = {}
        actual = _training_background_normalized(tmp_path, run, maximum=maximum, provenance=binding)
        rows = binding['source_rows']
        expected_rows = train if maximum >= len(train) else [train[i] for i in np.sort(np.random.default_rng(31+1907).choice(len(train), size=maximum, replace=False))]
        assert rows == expected_rows == seen[-1]
        assert not set(rows) & set(split.role_source_rows['validation'])
        assert not set(rows) & set(split.role_source_rows['test'])
        assert binding['row_identities'] == [row_identity(run.dataset_fingerprint, r) for r in rows]
        assert binding['count'] == len(rows) and binding['run_id'] == str(run.run_id)
        assert binding['split_contract_id'] == str(split.split_id)
        assert binding['split_identity'] == split.split_identity
        assert binding['preprocessing_artifact_sha256'] == run.preprocessing_artifact_sha256
        assert binding['categorical_columns'] == ['category']
        expected = independent_values(tmp_path, frame, run, rows)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        again = {}; repeated = _training_background_normalized(tmp_path, run, maximum=maximum, provenance=again)
        assert binding == again
        np.testing.assert_array_equal(actual, repeated)
        print('BACKGROUND_JSON='+json.dumps({'family':family, 'mode':mode, 'provenance':binding, 'validation_overlap':[], 'test_overlap':[], 'expected':expected.tolist(), 'actual':actual.tolist(), 'max_abs_error':float(np.max(np.abs(actual-expected)))}))
    if family == 'GROUP':
        with ArtifactStore(tmp_path).open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as handle:
            assert 'test_only' not in json.load(handle)['categorical_encoding']['categories']['category']


def test_implicit_random_holdout_uses_actual_saved_fit_ids(tmp_path, monkeypatch):
    observed = []
    original = TabularDataset.split
    def spy(self, config, *args, **kwargs):
        result = original(self, config, *args, **kwargs)
        observed.append(result.train_indices.tolist())
        return result
    monkeypatch.setattr(TabularDataset, 'split', spy)
    frame, split, run = make_run(tmp_path, family=None, mode='none')
    assert split is None and observed
    original_train = sorted(observed[-1])
    monkeypatch.setattr(TabularDataset, 'split', lambda *_a, **_k: pytest.fail('Unexpected re-split'))
    binding = {}
    actual = _training_background_normalized(tmp_path, run, maximum=64, provenance=binding)
    assert binding['membership'] == 'frozen_preprocessing_fit_identities'
    assert binding['source_rows'] == original_train
    np.testing.assert_allclose(actual, independent_values(tmp_path, frame, run, original_train), rtol=0, atol=1e-12)
    print('IMPLICIT_JSON='+json.dumps(binding))


@pytest.mark.parametrize('fault', ['missing_split', 'split_id', 'split_identity', 'feature_order', 'preprocessor_hash', 'blob_damage', 'pipeline_order', 'dataset_artifact', 'missing_fit_provenance'])
def test_frozen_background_fails_closed(tmp_path, fault):
    from ruflex.application.evidence import BackgroundProvenanceError
    from ruflex.application.artifacts import ArtifactMetadata
    from uuid import uuid4
    frame, split, run = make_run(tmp_path, categorical=True)
    if fault == 'missing_split':
        run.split.split_contract_id = None
    elif fault == 'split_id':
        path = tmp_path/'data'/'splits'/f'{split.split_id}.json'
        value = json.loads(path.read_text(encoding='utf-8')); value['split_id'] = str(uuid4()); path.write_text(json.dumps(value), encoding='utf-8')
    elif fault == 'split_identity':
        run.split.split_identity = '0'*64
    elif fault == 'feature_order':
        run.feature_columns = list(reversed(run.feature_columns))
    elif fault == 'preprocessor_hash':
        store = ArtifactStore(tmp_path)
        wrong = store.ingest_bytes(b'{"format":"unrelated"}', metadata=ArtifactMetadata(media_type='application/json', source_kind='generated'))
        run.preprocessing_artifact_sha256 = wrong.sha256
    elif fault == 'blob_damage':
        store = ArtifactStore(tmp_path)
        store._blob(run.preprocessing_artifact_sha256).write_bytes(b'corrupted')
    elif fault == 'pipeline_order':
        path = tmp_path/'data'/'transforms'/f'{run.transform_pipeline_id}.json'
        value = json.loads(path.read_text(encoding='utf-8')); value['feature_order'].reverse(); path.write_text(json.dumps(value), encoding='utf-8')
    elif fault == 'dataset_artifact':
        run.dataset_artifact_sha256 = '1'*64
    elif fault == 'missing_fit_provenance':
        run.preprocessing_artifact_sha256 = None
    with pytest.raises(BackgroundProvenanceError, match='XAI_BACKGROUND_PROVENANCE_UNAVAILABLE') as error:
        _training_background_normalized(tmp_path, run)
    print(f'REFUSAL {fault}: {error.value}')


def _hash_files(root, directories):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for directory in directories for p in (root/directory).rglob('*') if p.is_file()}


def _job(client, sid, response, *, expected='succeeded'):
    assert response.status_code == 202, response.text
    job = response.json(); job_id = job['job_id']
    deadline = time.monotonic()+90
    while job['status'] in {'queued', 'running'} and time.monotonic() < deadline:
        time.sleep(.03)
        response = client.get(f'/api/projects/{sid}/evidence/explanation-jobs/{job_id}')
        assert response.status_code == 200, response.text
        job = response.json()
    assert job['status'] == expected, job
    assert job['job_id'] == job_id
    return job


@pytest.mark.parametrize('method,kind,categorical', [('shap','linear_regression',True), ('gradient_shap','flat_neuro_fuzzy',False)])
def test_real_sync_and_async_shap_reopen_and_firewall(tmp_path, monkeypatch, method, kind, categorical):
    from fastapi.testclient import TestClient
    from ruflex.api.main import app
    from ruflex.application.model_runtime import predict_persisted_run
    from ruflex.application.training import _research_access_path
    from ruflex.data.datasets import NormalizationArtifact
    client = TestClient(app)
    root = tmp_path/'project'
    response = client.post('/api/projects', json={'path':str(root), 'name':'Synthetic XAI frozen background'})
    assert response.status_code == 201, response.text
    sid = response.json()['session_id']
    frame, split, run = make_run(root, categorical=categorical, model_kind=kind)
    source_hashes = _hash_files(root, ['runs','data','artifacts','objects'])
    marker = _research_access_path(root, run.dataset_fingerprint)
    assert not marker.exists()
    train = set(split.role_source_rows['train']); selected = []
    original = NormalizationArtifact.transform_frame
    def observe(self, subset):
        selected.append(list(subset.index))
        assert set(subset.index) <= train
        return original(self, subset)
    monkeypatch.setattr(NormalizationArtifact, 'transform_frame', observe)
    monkeypatch.setattr(TabularDataset, 'split', lambda *_a, **_k: pytest.fail('XAI attempted fit/split'))
    sample = {'x': 22.0}
    if categorical:
        sample['category'] = 1.0  # established API numeric ordinal input
    request = {'session_id': sid, 'run_id':str(run.run_id), 'sample':sample,'method':method}
    sync = client.post('/api/projects/evidence/explanations',json=request)
    assert sync.status_code == 201, sync.text
    one = sync.json()
    assert one['explainer_key'] == method and one['explainer_version'] == '2'
    provenance = json.loads(one['generation_parameters']['background_provenance'])
    rows = provenance['source_rows']
    assert rows == selected[-1] and set(rows) <= train
    assert not (set(rows) & set(split.role_source_rows['validation']+split.role_source_rows['test']))
    matrix = independent_values(root,frame,run,rows)
    # Independent expected base: actual persisted model predictions at each
    # independently transformed selected TRAIN row, not an explainer mock.
    expected_base = float(np.mean(predict_persisted_run(root,run,matrix).prediction))
    assert one['base_value'] == pytest.approx(expected_base, rel=1e-6, abs=1e-5)
    if method == 'shap':
        assert one['completeness_error'] < 1e-7
        assert 'ordinal codes' in one['feature_representation']
    else:
        assert np.isfinite(one['completeness_error'])  # stochastic quadrature is approximate
    checked = client.post('/api/projects/evidence/explanation-checks',json={'session_id':sid,'explanation_id':one['explanation_id']})
    assert checked.status_code == 201, checked.text
    first_check = checked.json()
    assert any(c['name']=='repeatability' and c['status']=='PASS' for c in first_check['checks'])
    generated = _job(client,sid,client.post('/api/projects/evidence/explanation-jobs',json=request))
    two_id = generated['output']['explanation_id']
    two = client.get(f'/api/projects/{sid}/evidence/explanations/{two_id}').json()
    assert two['explanation_id'] == two_id != one['explanation_id']
    assert two['run_id'] == one['run_id'] == str(run.run_id)
    assert two['generation_parameters'] == one['generation_parameters']
    assert two['reference_identity'] == one['reference_identity']
    assert two['prediction'] == pytest.approx(one['prediction'],rel=1e-7,abs=1e-7)
    assert two['base_value'] == pytest.approx(one['base_value'],rel=1e-8,abs=1e-8)
    np.testing.assert_allclose([a['attribution'] for a in two['attributions']], [a['attribution'] for a in one['attributions']], rtol=1e-8, atol=1e-8)
    checked_job = _job(client,sid,client.post('/api/projects/evidence/explanation-check-jobs',json={'session_id':sid,'explanation_id':two_id}))
    check_id = checked_job['output']['check_id']
    second_check = client.get(f'/api/projects/{sid}/evidence/explanation-checks/{check_id}').json()
    assert second_check['check_id'] == check_id and second_check['explanation_id'] == two_id and second_check['run_id'] == str(run.run_id)
    assert any(c['name']=='repeatability' and c['status']=='PASS' for c in second_check['checks'])
    assert first_check['status'] == second_check['status']
    # Portable verification must preserve v2 identities without claiming raw replay.
    from ruflex.application.verification_bundle import validate_verification_bundle
    assurance = client.post('/api/projects/evidence/assurance-cases', json={'session_id': sid})
    assert assurance.status_code == 201, assurance.text
    bundle = client.post('/api/projects/evidence/verification-bundles', json={'session_id': sid})
    assert bundle.status_code == 201, bundle.text
    portable = validate_verification_bundle(Path(bundle.json()['path']))
    assert portable.status == 'PASS', portable.errors
    assert any('SHAP frozen TRAIN' in warning for warning in portable.warnings)
    print('PORTABLE_JSON='+portable.model_dump_json())
    assert client.post('/api/projects/close',json={'session_id':sid}).status_code == 204
    sid = client.post('/api/projects/open',json={'path':str(root),'read_only':True}).json()['session_id']
    assert client.get(f'/api/projects/{sid}/evidence/explanations/{two_id}').json() == two
    assert client.get(f'/api/projects/{sid}/evidence/explanation-checks/{check_id}').json() == second_check
    assert client.get(f'/api/projects/{sid}/evidence/explanation-jobs/{generated["job_id"]}').json()['output'] == generated['output']
    assert client.get(f'/api/projects/{sid}/integrity').json()['status'] == 'PASS'
    readonly_hashes = _hash_files(root,['runs','data','artifacts','objects','jobs','evidence'])
    for endpoint in ('explanations','explanation-jobs','explanation-checks','explanation-check-jobs'):
        body = {**request,'session_id':sid} if endpoint in ('explanations','explanation-jobs') else {'session_id':sid,'explanation_id':two_id}
        assert client.post('/api/projects/evidence/'+endpoint,json=body).status_code == 403
    assert readonly_hashes == _hash_files(root,['runs','data','artifacts','objects','jobs','evidence'])
    assert source_hashes == _hash_files(root,['runs','data','artifacts','objects'])
    assert not marker.exists() and not list(root.glob('analyses/final-tests/*.json'))
    print('API_JSON='+json.dumps({'method':method,'run_id':str(run.run_id),'sync':one,'sync_check':first_check,'async_generation_job':generated,'async':two,'async_check_job':checked_job,'async_check':second_check,'independent_base':expected_base,'selected_rows':selected,'source_hashes_unchanged':True,'read_only_hashes_unchanged':True,'test_access_marker_exists':False,'reopen':'PASS'}))


def test_corrupt_background_and_legacy_replay_api_fail_closed(tmp_path):
    from fastapi.testclient import TestClient
    from ruflex.api.main import app
    from ruflex.domain.evidence import ExplanationContract, explanation_reference_identity
    client=TestClient(app); root=tmp_path/'project'
    sid=client.post('/api/projects',json={'path':str(root),'name':'Synthetic corruption'}).json()['session_id']
    _, split, run=make_run(root)
    request={'session_id':sid,'run_id':str(run.run_id),'sample':{'x':22.0},'method':'shap'}
    response=client.post('/api/projects/evidence/explanations',json=request)
    assert response.status_code == 201,response.text
    explanation=response.json(); eid=explanation['explanation_id']
    path=root/'evidence'/'explanations'/f'{eid}.json'; original=path.read_bytes()
    # A self-consistent rechecksummed declaration still cannot certify
    # a TEST row in the actual background selection.
    tampered=ExplanationContract.model_validate_json(original)
    binding=json.loads(tampered.generation_parameters['background_provenance'])
    binding['source_rows'][0]=split.role_source_rows['test'][0]
    tampered.generation_parameters['background_provenance']=json.dumps(binding,sort_keys=True,separators=(',',':'))
    tampered.reference_identity=explanation_reference_identity(tampered)
    path.write_text(tampered.model_dump_json(),encoding='utf-8')
    report=client.get(f'/api/projects/{sid}/integrity').json()
    assert report['status']=='FAIL'
    assert any(i['code']=='EXPLANATION_BACKGROUND_PROVENANCE_MISMATCH' for i in report['issues'])
    check=client.post('/api/projects/evidence/explanation-checks',json={'session_id':sid,'explanation_id':eid})
    assert check.status_code==201 and check.json()['status']=='FAILED',check.text
    # Synthetic schema-v3/v1 record exercises backward readability and
    # refusal to certify under the new runtime. It is not a historical run.
    legacy=ExplanationContract.model_validate_json(original)
    legacy.explainer_version='1'; legacy.generation_parameters.pop('background_provenance'); legacy.reference_identity=explanation_reference_identity(legacy)
    legacy_bytes=legacy.model_dump_json().encode(); path.write_bytes(legacy_bytes)
    before=_hash_files(root,['evidence'])
    assert client.get(f'/api/projects/{sid}/evidence/explanations/{eid}').json()['explainer_version']=='1'
    denied=client.post('/api/projects/evidence/explanation-checks',json={'session_id':sid,'explanation_id':eid})
    assert denied.status_code==422 and 'EXPLAINER_REPLAY_VERSION_UNAVAILABLE' in denied.text
    assert before==_hash_files(root,['evidence']) and path.read_bytes()==legacy_bytes
    path.write_bytes(original)
    # Corrupt the real saved artifact, not a calculation mock.
    store=ArtifactStore(root); blob=store._blob(run.preprocessing_artifact_sha256)
    pristine=blob.read_bytes(); blob.write_bytes(b'damaged')
    before=_hash_files(root,['evidence'])
    denied_generation=client.post('/api/projects/evidence/explanations',json=request)
    assert denied_generation.status_code==422 and 'XAI_BACKGROUND_PROVENANCE_UNAVAILABLE' in denied_generation.text
    failed=_job(client,sid,client.post('/api/projects/evidence/explanation-jobs',json=request),expected='failed')
    assert not failed['output'] and 'XAI_BACKGROUND_PROVENANCE_UNAVAILABLE' in failed['error']
    denied_check=client.post('/api/projects/evidence/explanation-checks',json={'session_id':sid,'explanation_id':eid})
    assert denied_check.status_code==422 and 'XAI_BACKGROUND_PROVENANCE_UNAVAILABLE' in denied_check.text
    assert before==_hash_files(root,['evidence'])
    blob.write_bytes(pristine)
    # Explicit rerun, not automatic retry, now succeeds on the restored bytes.
    resumed=_job(client,sid,client.post('/api/projects/evidence/explanation-jobs',json=request))
    assert resumed['output']['explanation_id']!=eid
    print('FAIL_CLOSED_JSON='+json.dumps({'tampered_integrity':report,'tampered_check':check.json(),'legacy_refusal':denied.json(),'damaged_generation':denied_generation.json(),'damaged_job':failed,'damaged_check':denied_check.json(),'explicit_new_job':resumed}))
