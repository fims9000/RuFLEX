"""Disposable release-parity regression cases; no historical dataset or TEST."""
from pathlib import Path
from uuid import UUID
import json
import shutil
import sys
import numpy as np
import pytest
from fastapi.testclient import TestClient
from ruflex.api.main import app
from ruflex.application import training as tr
from ruflex.application.datasets import load_dataset_frame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pr01_close_fixtures import prepare


def _open(client, root, read_only=False):
    r = client.post('/api/projects/open', json={'path':str(root), 'read_only':read_only})
    assert r.status_code == 200, r.text
    return r.json()['session_id']


def test_analysis_interrupted_marker_is_fail_closed(tmp_path, monkeypatch):
    """Inject interruption just before first inference; no actual TEST prediction."""
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA', '1')
    _, view = prepare(tmp_path)
    root = tmp_path / 'projects/research-positive'
    client = TestClient(app)
    sid = _open(client, root)
    cell = view['cells'][0]
    run = tr.load_training_run(root, UUID(cell['run_id']))
    marker = tr._research_access_path(root, run.dataset_fingerprint)
    assert not marker.exists()
    payload = {'session_id':sid,'evaluation_id':cell['evaluation_id']}
    # A bad binding cannot open the TEST boundary.
    refused = client.post('/api/projects/analyses/final-test',json={**payload,'threshold_id':'00000000-0000-0000-0000-000000000001'})
    assert refused.status_code in {404,422} and not marker.exists(), refused.text
    readonly = _open(client, root, read_only=True)
    assert client.post('/api/projects/analyses/final-test',json={**payload,'session_id':readonly}).status_code==403
    def interrupted(*args, **kwargs):
        saved=json.loads(marker.read_text())
        assert saved['evaluation_ids']==[cell['evaluation_id']]
        assert saved['dataset_fingerprint']==run.dataset_fingerprint
        raise tr.TrainingError('Synthetic process interruption before inference')
    monkeypatch.setattr(tr,'_predict_persisted_run_normalized',interrupted)
    result=client.post('/api/projects/analyses/final-test',json=payload)
    assert result.status_code==422 and marker.exists(),result.text
    assert not list((root/'analyses/final-tests').glob('*.json'))
    sid=_open(client,root)
    status=client.get(f'/api/projects/{sid}/analyses/final-test/latest')
    assert status.status_code==409 and status.json()['code']=='TEST_ALREADY_OPENED' and 'USED_PARTIAL' in status.text,status.text
    again=client.post('/api/projects/analyses/final-test',json={**payload,'session_id':sid})
    assert again.status_code==422 and 'USED_PARTIAL' in again.text,again.text
    with pytest.raises(tr.TrainingError):tr._ensure_validation_policy_selection_open(root)
    assert not list((root/'analyses/final-tests').glob('*.json'))


def test_sync_xai_existing_flat_run_and_research(tmp_path, monkeypatch):
    """Reuse the accepted four-fit fixture, with Windows flags active."""
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA', '1')
    jid, view = prepare(tmp_path)
    root=tmp_path/'projects/research-positive'
    client=TestClient(app);sid=_open(client,root)
    run=next(tr.load_training_run(root,UUID(c['run_id'])) for c in view['cells'] if tr.load_training_run(root,UUID(c['run_id'])).model_kind=='flat_neuro_fuzzy')
    frame=load_dataset_frame(root)
    row=run.prediction_preview[0].source_row
    sample={n:float(frame.loc[row,n]) for n in run.feature_columns}
    results=[]
    for method in ('occlusion','shap','integrated_gradients','gradient_shap'):
        req={'session_id':sid,'run_id':str(run.run_id),'sample':sample,'method':method}
        e=client.post('/api/projects/evidence/explanations',json=req)
        assert e.status_code==201,e.text
        e=e.json();assert e['family']==method and e['run_id']==str(run.run_id) and e['sample']==sample
        check=client.post('/api/projects/evidence/explanation-checks',json={'session_id':sid,'explanation_id':e['explanation_id']})
        assert check.status_code==201,check.text
        c=check.json();assert c['explanation_id']==e['explanation_id'] and c['status'] in {'PASSED_AVAILABLE_CHECKS','WARNING'},c
        results.append((e,c));print(method,e['explanation_id'],c['check_id'],c['status'])
    sid=_open(client,root)
    for e,c in results:
        assert client.get(f"/api/projects/{sid}/evidence/explanations/{e['explanation_id']}").json()==e
        assert client.get(f"/api/projects/{sid}/evidence/explanation-checks/{c['check_id']}").json()==c
    unsupported=client.post('/api/projects/evidence/explanations',json={'session_id':sid,'run_id':str(run.run_id),'sample':sample,'method':'tree_shap'})
    assert unsupported.status_code==422,unsupported.text
    assert client.get(f'/api/projects/{sid}/integrity').json()['status']=='PASS'
    # Research binds its explanation to a saved VALIDATION row and checks it.
    from ruflex.application.research import explain_cell, saved_explanations
    key=next(c['key'] for c in view['cells'] if c['run_id']==str(run.run_id))
    result=explain_cell(root,jid,key,row,'shap')
    assert result['explanation']['run_id']==str(run.run_id) and result['source_row']==row
    assert result['check']['status']=='PASSED_AVAILABLE_CHECKS',result['check']
    assert any(e['explanation']['explanation_id']==result['explanation']['explanation_id'] for e in saved_explanations(root,jid,key))
    assert not tr._research_access_path(root,run.dataset_fingerprint).exists()
    print('Research SHAP saved/read, no TEST access')


def test_binary_tie_policy_native_tree_models():
    """Controlled exact tie: RuFLEX threshold is inclusive, not sklearn argmax."""
    from ruflex.runtime import builtin_runtime_registry
    from ruflex.runtime.contracts import FitRequest, PredictionRequest
    # Equal classes, identical coordinates force a single balanced leaf/raw score.
    x=np.zeros((4,1)); y=np.array([0,1,0,1]); validation=np.zeros((2,1))
    for key in ('native_decision_tree','native_random_forest','native_gradient_boosting'):
        adapter=builtin_runtime_registry().resolve_model_adapter(key)
        # RF bootstrap is random; choose the deterministic seed yielding an exact
        # half from two equally weighted leaves, not a learned hyperparameter.
        params={'max_depth':1,'n_estimators':2,'learning_rate':.1}
        req=FitRequest(task='binary_classification',feature_names=('x',),X_train=x,y_train=y,X_validation=validation,y_validation=np.array([0,1]),split_seed=17,training_seed=0,split_identity="fixture",validated_parameters=params,preprocessing_identity='fixture')
        fitted=adapter.fit(req)
        replay=adapter.predict(PredictionRequest(task='binary_classification',feature_names=('x',),features=validation,artifact=fitted.serialized_artifact,model_spec=fitted.model_spec,preprocessing_identity='fixture'))
        assert replay.probability==pytest.approx([.5,.5]), (key,replay)
        assert replay.prediction==[1.,1.]
        rows,_,_=tr._validation_payload('binary_classification',np.array([0,1]),np.array(fitted.validation_raw_predictions))
        assert [r.predicted_label for r in rows]==[1,1]
        assert [r.probability for r in rows]==pytest.approx([.5,.5])
        _,_,labels=tr._classification_metrics_at_threshold(np.array([0,1]),np.array([.5,.5]),.5)
        assert labels.tolist()==[1,1]
        print(key,'p=.5 -> 1 in validation, replay, threshold')


def test_catalog_missing_pairs(tmp_path, monkeypatch):
    """Ordinary training API, one fit per previously unqualified pair, no TEST."""
    import pandas as pd
    from ruflex.application.evidence import predict_run_sample
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA', '1')
    rng=np.random.default_rng(42)
    x=rng.normal(size=(60,3))
    for task, kinds in [('regression', ['decision_tree','random_forest','gradient_boosting','mlp']), ('binary_classification',['logistic_regression','decision_tree','random_forest','gradient_boosting','mlp','flat_neuro_fuzzy'])]:
        root=tmp_path/task
        client=TestClient(app)
        sid=client.post('/api/projects',json={'path':str(root),'name':task}).json()['session_id']
        frame=pd.DataFrame(x,columns=['a','b','c']); frame['target']=x[:,0]+.5*x[:,1]-.3*x[:,2] if task=='regression' else (x[:,0]+.5*x[:,1]-.3*x[:,2]>0).astype(int)
        r=client.post('/api/projects/dataset/confirm',json={'session_id':sid,'csv_text':frame.to_csv(index=False),'target':'target','task':task,'id_columns':[]});assert r.status_code==200,r.text
        for kind in kinds:
            r=client.post('/api/projects/training/run',json={'session_id':sid,'model_kind':kind,'seed':17,'max_epochs':2,'patience':2,'batch_size':16,'max_rules':3,'n_estimators':3,'max_depth':2,'hidden_units':4,'normalization':'minmax' if kind=='random_forest' else 'standard'})
            assert r.status_code==201,(task,kind,r.text)
            run=r.json(); rid=run['run_id']; assert run['validation_metrics'] and run['split']['test_status']=='LOCKED_NOT_EVALUATED'
            if task=='binary_classification':assert run['confusion_matrix'] is not None
            evaluation=client.post('/api/projects/analyses/evaluations',json={'session_id':sid,'run_id':rid});assert evaluation.status_code==201,evaluation.text
            ev=evaluation.json(); assert ev['run_id']==rid and ev['metrics']==run['validation_metrics']
            saved=tr.load_training_run(root,UUID(rid)); errors=[]
            for pred in saved.prediction_preview[:3]:
                sample={n:float(frame.loc[pred.source_row,n]) for n in saved.feature_columns}
                actual=predict_run_sample(root,UUID(rid),sample)
                expected=pred.probability if task=='binary_classification' else pred.prediction
                errors.append(abs(actual-expected))
            assert max(errors)<1e-5,(kind,errors)
            sid=_open(client,root)
            assert client.get(f'/api/projects/{sid}/training/runs/{rid}').json()==run
            assert client.get(f'/api/projects/{sid}/analyses/evaluations/{ev["evaluation_id"]}').json()==ev
            print('PAIR',json.dumps({'task':task,'model':kind,'run_id':rid,'evaluation_id':ev['evaluation_id'],'metrics':ev['metrics'],'replay_max_abs':max(errors)},ensure_ascii=False),flush=True)
            if kind=='logistic_regression':
                base={'session_id':sid,'evaluation_id':ev['evaluation_id']}
                cal=client.post('/api/projects/analyses/calibrations',json=base);assert cal.status_code==201,cal.text
                cal=cal.json(); threshold=client.post('/api/projects/analyses/thresholds',json={**base,'calibration_id':cal['calibration_id'],'objective':'f1'});assert threshold.status_code==201,threshold.text
                threshold=threshold.json(); policy=client.post('/api/projects/analyses/selective-policies',json={**base,'calibration_id':cal['calibration_id'],'threshold_id':threshold['threshold_id'],'confidence_cutoff':.8});assert policy.status_code==201,policy.text
                sid=_open(client,root)
                for name,obj in [('calibrations',cal),('thresholds',threshold),('selective-policies',policy.json())]:assert client.get(f'/api/projects/{sid}/analyses/{name}/latest').json()==obj
                print('binary calibration/threshold/selective saved and reopened, TEST locked',flush=True)
            if kind=='decision_tree' and task=='binary_classification':
                sample={n:float(frame.loc[saved.prediction_preview[0].source_row,n]) for n in saved.feature_columns}
                exp=client.post('/api/projects/evidence/explanations',json={'session_id':sid,'run_id':rid,'sample':sample,'method':'tree_shap'});assert exp.status_code==201,exp.text
                exp=exp.json();assert exp['family']=='tree_shap'
                chk=client.post('/api/projects/evidence/explanation-checks',json={'session_id':sid,'explanation_id':exp['explanation_id']});assert chk.status_code==201,chk.text
                assert chk.json()['status']=='PASSED_AVAILABLE_CHECKS',chk.text
                sid=_open(client,root);assert client.get(f'/api/projects/{sid}/evidence/explanations/{exp["explanation_id"]}').json()==exp
                assert client.get(f'/api/projects/{sid}/evidence/explanation-checks/{chk.json()["check_id"]}').json()==chk.json()
                print('TreeSHAP ordinary run',exp['explanation_id'],chk.json()['check_id'],chk.json()['status'],flush=True)
        assert client.get(f'/api/projects/{sid}/integrity').json()['status']=='PASS'
        assert not tr._research_access_path(root,saved.dataset_fingerprint).exists()
