"""Product-level 01B tests on synthetic data, no historical scientific reruns."""
from __future__ import annotations
import io
import json
import time
import zipfile
from pathlib import Path
from uuid import UUID
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from ruflex.api.main import app
from ruflex.application import research as re, training as tr
from ruflex.application.model_runtime import frozen_training_background, predict_persisted_run
from ruflex.application.evidence import _training_background_normalized
from ruflex.data.datasets import TabularDataset
from ruflex.domain.research import ResearchPlanInput
from ruflex.sdk.project import Project
from ruflex.core.enums import TaskType
from ruflex.training.config import ModelTrainingConfig, FineTuningOptions
from sigmoid01b_probe import frame, setup, snapshot, PARAMS, SEEDS, TASKS
from test_external_prediction import call, independent_matrix, prevent_fit_and_original_read
from test_xai_frozen_background import independent_values


def req(response, status):
    assert response.status_code == status, response.text
    return response.json() if response.content else None


def opened(client, root, *, read_only=False):
    return req(client.post('/api/projects/open',json={'path':str(root),'read_only':read_only}),200)['session_id']


def train(root, split, seed=11, **extra):
    return tr.train_model(root,model_kind='flat_neuro_fuzzy',training_seed=seed,split_contract_id=str(split.split_id),**{**PARAMS,'membership_kind':'sigmoid',**extra})


def api_train(client, sid, split, **extra):
    return req(client.post('/api/projects/training/run',json={'session_id':sid,'model_kind':'flat_neuro_fuzzy','training_seed':11,'split_contract_id':str(split.split_id),**PARAMS,'membership_kind':'sigmoid',**extra}),201)


@pytest.mark.parametrize('task',TASKS)
def test_flat_api_frozen_init_diagnostics_inspect_reopen_and_external(tmp_path, monkeypatch, task):
    f, split=setup(tmp_path/'p',task);root=tmp_path/'p';client=TestClient(app);sid=opened(client,root)
    j=api_train(client,sid,split); run=tr.load_training_run(root,UUID(j['run_id']))
    assert run.model_spec['membership_kind']=='sigmoid' and run.declared_training_config['parameters']['membership_kind']=='sigmoid'
    assert run.split.test_status=='LOCKED_NOT_EVALUATED'
    values, binding=frozen_training_background(root,run,maximum=1000)
    rows=binding['source_rows']; assert rows==sorted(split.role_source_rows['train'])
    assert not set(rows)&(set(split.role_source_rows['validation'])|set(split.role_source_rows['test']))
    expected=independent_values(root,f,run,rows)
    np.testing.assert_allclose(values,expected,rtol=0,atol=1e-12)
    for i,v in enumerate(run.model_spec['feature_block']['variables']):
        q=np.quantile(expected[:,i],[.05,.95]); m=v['membership']; lo,hi=q
        np.testing.assert_allclose(m['working_range'],q,rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(m['centers'],[lo+(hi-lo)/4,(lo+hi)/2,(lo+hi)/2],rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(m['slopes'],np.array([-1,-1,1])*2*np.log(9)/(hi-lo),rtol=1e-6,atol=1e-6)
    d=run.training_summary['sigmoid_diagnostics']; assert set(d)=={'before','after'}
    for before,after in zip(d['before']['layers'],d['after']['layers'],strict=True):
        assert before['rows']==after['rows']==len(rows)
        assert after['near_zero_raw_sum_rows']==0 and 0<after['min_normalized_rule_sum']<=after['max_normalized_rule_sum']<=1.000001
        assert any(a['centers']!=b['centers'] and a['slopes']!=b['slopes'] for a,b in zip(before['variables'],after['variables']))
    route=f'/api/projects/{sid}/training/runs/{run.run_id}/fnf'
    structure=req(client.get(route),200); assert structure['trained_config']==run.model_spec['trained_config']; assert structure['membership_kind']=='sigmoid'
    for layer,diag in zip(structure['layers'],d['after']['layers'],strict=True):
        for a,b in zip(layer['variables'],diag['variables'],strict=True):
            assert a['kind']=='SigmoidMembership' and a['centers']==b['centers'] and a['slopes']==b['slopes'] and a['working_range']==b['working_range']
    assert client.post('/api/projects/close',json={'session_id':sid}).status_code==204
    sid=opened(client,root); assert req(client.get(f'/api/projects/{sid}/training/latest'),200)['run_id']==str(run.run_id)
    assert req(client.get(f'/api/projects/{sid}/training/runs/{run.run_id}/fnf'),200)==structure
    exp=predict_persisted_run(root,run,independent_matrix(root,run,[[.2,-.4],[-.7,.8]]))
    bio=io.BytesIO();pd.DataFrame({'x':[.2,-.7],'z':[-.4,.8]}).to_excel(bio,index=False)
    prevent_fit_and_original_read(monkeypatch,run)
    for raw,filename in [(b'x,z\n0.2,-0.4\n-0.7,0.8\n','new.csv'),(bio.getvalue(),'new.xlsx')]:
        result=req(call(client,sid,run,raw,filename=filename),201)['result'];assert result['run_id']==str(run.run_id)
        np.testing.assert_allclose([r['prediction'] for r in result['rows']],exp.prediction,rtol=1e-6,atol=1e-6)
        if task=='binary_classification':np.testing.assert_allclose([r['probability'] for r in result['rows']],exp.probability,atol=1e-8)
    print('INIT_DIAGNOSTICS='+json.dumps({'task':task,'binding':binding,'expected_quantiles':np.quantile(expected,[.05,.95],axis=0).tolist(),'diagnostics':d}))


@pytest.mark.parametrize('task',TASKS)
def test_xai_sigmoid_train_background_and_four_methods(tmp_path,monkeypatch,task):
    root=tmp_path/'p';f,split=setup(root,task);run=train(root,split);client=TestClient(app);sid=opened(client,root)
    def forbidden(*a,**k):pytest.fail('XAI refit or re-split the dataset')
    monkeypatch.setattr(TabularDataset,'split',forbidden)
    binding={};bg=_training_background_normalized(root,run,maximum=32,provenance=binding)
    assert set(binding['source_rows'])<=set(split.role_source_rows['train'])
    np.testing.assert_allclose(bg,independent_values(root,f,run,binding['source_rows']),atol=1e-12,rtol=0)
    row=run.prediction_preview[0].source_row;sample={c:float(f.loc[row,c]) for c in run.feature_columns}
    results={}
    for method in ('occlusion','shap','integrated_gradients','gradient_shap'):
        e=req(client.post('/api/projects/evidence/explanations',json={'session_id':sid,'run_id':str(run.run_id),'sample':sample,'method':method}),201)
        assert e['run_id']==str(run.run_id) and e['model_artifact_sha256']==run.model_artifact_sha256 and e['family']==method
        c=req(client.post('/api/projects/evidence/explanation-checks',json={'session_id':sid,'explanation_id':e['explanation_id']}),201)
        assert c['status'] in ('PASSED_AVAILABLE_CHECKS','WARNING'),c
        if method in ('shap','gradient_shap'):
            actual=json.loads(e['generation_parameters']['background_provenance'])
            assert set(actual['source_rows']) <= set(split.role_source_rows['train'])
            assert actual['split_identity']==run.split.split_identity
            v,proof=frozen_training_background(root,run,maximum=actual['maximum'])
            assert actual['source_rows']==proof['source_rows'] and actual['row_identities']==proof['row_identities']
            np.testing.assert_allclose(v,independent_values(root,f,run,actual['source_rows']),atol=1e-12,rtol=0)
        results[method]={'explanation':e,'check':c}
    print('XAI_SIGMOID='+json.dumps({'task':task,'background':binding,'methods':results}))
    assert not tr._research_access_path(root,run.dataset_fingerprint).exists()


@pytest.mark.parametrize('task',TASKS)
def test_sdk_sigmoid_save_load(tmp_path,task):
    torch.manual_seed(11)
    p=Project('SDK',task_type=task).from_dataframe(frame(task),target_column='target',random_state=31)
    p.infer_variables(membership_kind='sigmoid').configure_flat_model(max_rules=8)
    config=ModelTrainingConfig(task_type=TaskType(task),use_stagewise_pretraining=False,fine_tuning=FineTuningOptions(max_epochs=20,learning_rate=.01,batch_size=32,patience=8))
    p.train(config);assert p.test_metrics is None
    assert all(v.membership.kind.value=='sigmoid' for v in p.model_spec.decision_layer.variables)
    data=frame(task).loc[:2,['x','z']];expected=p.predict(data)
    p.save(tmp_path/'sdk.zip',include_dataset=True);q=Project.load(tmp_path/'sdk.zip')
    np.testing.assert_array_equal(q.predict(data),expected)
    assert 'sigmoid' in q.model_spec.to_dict()['feature_block']['variables'][0]['membership']['kind']


@pytest.mark.parametrize('task',TASKS)
def test_research_sigmoid_multiseed_and_frozen_test(tmp_path,task):
    root=tmp_path/'p';_,split=setup(root,task);client=TestClient(app);sid=opened(client,root)
    variants=[dict(name='sigmoid',model_kind='flat_neuro_fuzzy',membership_kind='sigmoid',seeds=list(SEEDS),rule_generation_mode='prototype_coverage'),dict(name='gaussian',model_kind='flat_neuro_fuzzy',seeds=[11])]
    plan=dict(name='synthetic matrix',split_id=str(split.split_id),variants=variants)
    job=req(client.post('/api/projects/research/plans',json={'session_id':sid,'plan':plan}),201);jid=job['job_id'];action={'session_id':sid,'experiment_id':jid}
    req(client.post('/api/projects/research/start',json=action),202)
    url=f'/api/projects/{sid}/research/plans/{jid}'
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        view=req(client.get(url),200)
        if not view['active'] and view['job']['status'] in ('succeeded','failed'):break
        time.sleep(.1)
    assert [c['status'] for c in view['cells']]==['SUCCEEDED']*4,view
    assert len(view['families'])==2 and view['families'][0]['count']==3 and view['families'][0]['complete']
    assert 'study:0' in view['job']['output'],view['job']['output']
    assert not tr._research_access_path(root,split.dataset_fingerprint).exists()
    for cell in view['cells']:
        obj=req(client.get(url+'/cells/'+cell['key']+'/fnf'),200)
        assert obj.get('membership_kind','gaussian')==('sigmoid' if cell['variant_index']==0 else 'gaussian')
    assert client.post('/api/projects/research/final-test',json={**action,'confirmed':False}).status_code==422
    req(client.post('/api/projects/research/final-test',json={**action,'confirmed':True}),202)
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        view=req(client.get(url),200)
        if not view['active'] and view['job']['output'].get('final_test_state') in ('USED','USED_PARTIAL'):break
        time.sleep(.1)
    assert view['job']['output']['final_test_state']=='USED',view
    marker=json.loads(tr._research_access_path(root,split.dataset_fingerprint).read_text())
    for cell in view['cells']:
        final=tr.load_final_test_evaluation(root,UUID(cell['final_test_id']))
        assert set(r.source_row for r in final.prediction_rows)==set(split.role_source_rows['test'])
        assert (str(final.threshold_id) if final.threshold_id else None)==marker.get('threshold_ids',{}).get(cell['evaluation_id'])
    assert client.post('/api/projects/research/final-test',json={**action,'confirmed':True}).status_code==422
    with pytest.raises(tr.TrainingError):train(root,split)
    data,_=re.export_experiment(root,UUID(jid))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert 'REPORT.md' in z.namelist() and 'metrics.csv' in z.namelist()
        assert not any(n.endswith('fnf-structure-error.txt') for n in z.namelist()),z.namelist()
        if task=='binary_classification':assert 'decision-threshold.json' in ' '.join(z.namelist())
    print('RESEARCH_SIGMOID='+json.dumps({'task':task,'view':view,'marker':marker}))


@pytest.mark.parametrize('task',TASKS)
def test_membership_binding_tampering(tmp_path,task):
    root=tmp_path/'p';_,split=setup(root,task);r=train(root,split)
    for key in ('membership_kind','fit_binding','trained_config'):
        bad=r.model_copy(deep=True);bad.model_spec[key]='gaussian' if key=='membership_kind' else {}
        with pytest.raises((ValueError,RuntimeError)):predict_persisted_run(root,bad,np.zeros((1,2)))
    bad=r.model_copy(deep=True);bad.declared_training_config['parameters']['membership_kind']='gaussian'
    with pytest.raises((ValueError,RuntimeError)):predict_persisted_run(root,bad,np.zeros((1,2)))


def test_catalog_and_reject_nonflat(tmp_path):
    client=TestClient(app);root=tmp_path/'p';_,split=setup(root,'regression');sid=opened(client,root)
    models=req(client.get('/api/models'),200);flat=next(m for m in models if m['adapter_key']=='native_flat_neuro_fuzzy')
    assert flat['defaults']['membership_kind']=='gaussian' and set(flat['parameter_constraints']['membership_kind']['enum'])=={'gaussian','sigmoid'}
    for kind,mf in [('flat_neuro_fuzzy','unknown'),('deep_fuzzy_feature_learning','sigmoid'),('linear_regression','sigmoid')]:
        r=client.post('/api/projects/training/run',json={'session_id':sid,'model_kind':kind,'membership_kind':mf,'seed':11});assert r.status_code==422,r.text

@pytest.mark.parametrize('task',TASKS)
def test_training_multiseed_api(tmp_path,task):
    root=tmp_path/'p';_,split=setup(root,task);client=TestClient(app);sid=opened(client,root)
    params={'session_id':sid,'name':'fixed seeds','model_kind':'flat_neuro_fuzzy','membership_kind':'sigmoid','seeds':list(SEEDS),'selection_metric':'rmse' if task=='regression' else 'f1','randomness_protocol':'TRAINING_VARIABILITY','split_contract_id':str(split.split_id),**PARAMS}
    study=req(client.post('/api/projects/training/studies',json=params),201)
    assert len(study['seed_runs'])==3 and all(r['model_spec']['membership_kind']=='sigmoid' and r['split']['test_status']=='LOCKED_NOT_EVALUATED' for r in study['seed_runs'])
    job=req(client.post('/api/projects/training/study-jobs',json=params),202)
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        job=req(client.get(f'/api/projects/{sid}/training/study-jobs/{job["job_id"]}'),200)
        if job['status'] not in ('QUEUED','RUNNING'):break
        time.sleep(.1)
    assert job['status']=='SUCCEEDED',job
    assert job['execution_config']['membership_kind']=='sigmoid'
    again=req(client.get(f'/api/projects/{sid}/training/studies/{job["study_id"]}'),200)
    for a,b in zip(study['seed_runs'],again['seed_runs'],strict=True):
        assert a['training_seed']==b['training_seed'] and a['validation_metrics']==b['validation_metrics'] and a['model_spec']['trained_config']==b['model_spec']['trained_config']
