"""Regression for SIGMOID-01B inspection: only actual saved VALIDATION rows."""
import hashlib
import json
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ruflex.api.main import app
from ruflex.application import model_runtime as replay, training
from ruflex.application.artifacts import ArtifactStore
from ruflex.application.datasets import row_identity
from ruflex.data.datasets import NormalizationArtifact, TabularDataset
from ruflex.runtime.errors import RuntimeIncompatibleError
from ruflex.runtime.builtins import _BuiltinAdapter
from sigmoid01b_probe import setup, PARAMS, TASKS
from test_xai_frozen_background import make_run, independent_values


def forbidden(*args, **kwargs):
    pytest.fail('Inspection attempted training, splitting or transform fitting')


def hash_files(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


def capture_split(monkeypatch):
    observed=[]
    original=TabularDataset.split
    def capture(self, config, *a, **kw):
        result=original(self, config, *a, **kw)
        observed.append(result)
        return result
    monkeypatch.setattr(TabularDataset, 'split', capture)
    return observed


@pytest.mark.parametrize('family', [None, 'RANDOM', 'GROUP', 'TEMPORAL'])
@pytest.mark.parametrize('mode', ['standard', 'minmax', 'none'])
def test_exact_validation_and_train_roles(tmp_path, monkeypatch, family, mode):
    observed=capture_split(monkeypatch)
    frame, split, run=make_run(tmp_path, family=family, mode=mode, categorical=True)
    original_split=observed[-1]
    train, val, test=map(lambda a: a.tolist(), (original_split.train_indices, original_split.validation_indices, original_split.test_indices))
    monkeypatch.setattr(TabularDataset,'split',forbidden)
    monkeypatch.setattr(_BuiltinAdapter,'fit',forbidden)
    before=hash_files(tmp_path)
    seen=[]; transform=NormalizationArtifact.transform_frame
    def spy(self, selected):
        seen.append(list(selected.index)); assert not set(selected.index)&set(test)
        return transform(self,selected)
    monkeypatch.setattr(NormalizationArtifact,'transform_frame',spy)
    rows, matrix=replay.frozen_validation_inputs(tmp_path,run)
    assert rows==val==seen[-1]
    np.testing.assert_allclose(matrix, original_split.validation_features, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matrix, independent_values(tmp_path,frame,run,val), rtol=0, atol=1e-12)
    bg, proof=replay.frozen_training_background(tmp_path,run,maximum=1000)
    assert seen[-1]==proof['source_rows']==sorted(train)
    np.testing.assert_allclose(bg,independent_values(tmp_path,frame,run,sorted(train)),rtol=0,atol=1e-12)
    with pytest.raises(RuntimeIncompatibleError,match='numeric'):
        replay.frozen_numeric_validation_inputs(tmp_path,run)
    assert hash_files(tmp_path)==before
    print('ROLE_PROOF='+json.dumps(dict(family=family,mode=mode,train=train,validation=val,test=test,transformed=seen)))


@pytest.mark.parametrize('family', [None, 'RANDOM'])
@pytest.mark.parametrize('fault', ['missing_row','duplicate','wrong_identity','train_row','test_row','order','missing_transform','wrong_dataset','model_damage','preprocessor_damage','pipeline_damage','wrong_split'])
def test_validation_rejects_damaged_provenance(tmp_path, monkeypatch, family, fault):
    observed=capture_split(monkeypatch)
    _, _, run=make_run(tmp_path,family=family)
    original_split=observed[-1]
    if fault=='missing_row':run.prediction_preview.pop()
    elif fault=='duplicate':run.prediction_preview[0].source_row=run.prediction_preview[1].source_row;run.prediction_preview[0].row_identity=run.prediction_preview[1].row_identity
    elif fault=='wrong_identity':run.prediction_preview[0].row_identity='row:bad'
    elif fault in ('train_row','test_row'):
        i=int((original_split.train_indices if fault=='train_row' else original_split.test_indices)[0]);run.prediction_preview[0].source_row=i;run.prediction_preview[0].row_identity=row_identity(run.dataset_fingerprint,i)
        # Even a self-consistent edited *persisted* preview cannot substitute a TEST row in a new run.
        (tmp_path/'runs'/f'{run.run_id}.json').write_text(run.model_dump_json(),encoding='utf-8')
    elif fault=='order':
        run.prediction_preview[0],run.prediction_preview[1]=run.prediction_preview[1],run.prediction_preview[0]
        for i,r in enumerate(run.prediction_preview):r.row=i
    elif fault=='missing_transform':run.transform_pipeline_id=None
    elif fault=='wrong_dataset':run.dataset_artifact_sha256='0'*64
    elif fault=='model_damage':ArtifactStore(tmp_path)._blob(run.model_artifact_sha256).write_bytes(b'damaged')
    elif fault=='preprocessor_damage':ArtifactStore(tmp_path)._blob(run.preprocessing_artifact_sha256).write_bytes(b'damaged')
    elif fault=='pipeline_damage':(tmp_path/'data'/'transforms'/f'{run.transform_pipeline_id}.json').write_text('{}',encoding='utf-8')
    elif fault=='wrong_split':run.split.split_identity='0'*64
    monkeypatch.setattr(TabularDataset,'split',forbidden)
    monkeypatch.setattr(replay,'_apply_frozen_preprocessing',forbidden)
    with pytest.raises(RuntimeIncompatibleError) as e:replay.frozen_validation_inputs(tmp_path,run)
    print('REFUSAL',family,fault,str(e.value))


@pytest.mark.parametrize('task',TASKS)
def test_implicit_flat_inspector_api_reopen(tmp_path,monkeypatch,task):
    root=tmp_path/'p';frame,_=setup(root,task)
    client=TestClient(app);sid=client.post('/api/projects/open',json={'path':str(root)}).json()['session_id']
    response=client.post('/api/projects/training/run',json={'session_id':sid,'model_kind':'flat_neuro_fuzzy','training_seed':11,'membership_kind':'sigmoid',**PARAMS})
    assert response.status_code==201,response.text
    run=training.load_training_run(root,UUID(response.json()['run_id']))
    assert not run.split.split_contract_id
    monkeypatch.setattr(TabularDataset,'split',forbidden);monkeypatch.setattr(_BuiltinAdapter,'fit',forbidden)
    route=lambda s:f'/api/projects/{s}/training/runs/{run.run_id}/fnf'
    first=client.get(route(sid));assert first.status_code==200,first.text
    structure=first.json();assert structure['role']=='VALIDATION' and structure['row_count']==run.split.validation_count
    assert structure['trained_config']==run.model_spec['trained_config']
    assert all(v['kind']=='SigmoidMembership' for l in structure['layers'] for v in l['variables'])
    assert client.post('/api/projects/close',json={'session_id':sid}).status_code==204
    sid=client.post('/api/projects/open',json={'path':str(root),'read_only':True}).json()['session_id']
    assert client.get(route(sid)).json()==structure
    assert not list(root.glob('analyses/final-tests/*.json'))
    print('INSPECTOR_PROOF',task,run.run_id,structure['row_count'])
