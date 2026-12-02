"""Targeted synthetic A/B receipts. No historical scientific TEST or model sweep."""
from pathlib import Path
from uuid import UUID, uuid4
from threading import Event
import hashlib
import io
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from ruflex.api.main import app
from ruflex.application import research as re, training as tr, evidence_jobs as ej
from ruflex.application.datasets import load_dataset_frame
from ruflex.application.execution import local_executor
from ruflex.application.jobs import load_job, persist_job

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from final_restore_fixture import prepare_matrix, wait_view, require
from pr01_close_fixtures import prepare


def open_project(client,root,read_only=False):
    return require(client.post('/api/projects/open',json={'path':str(root),'read_only':read_only}),200)['session_id']


def verify_final(root, receipt, view):
    assert view['job']['output']['final_test_state']=='USED' and not view['active']
    cells=view['cells']; expected=receipt['view']['cells']; split=receipt['split']
    marker=json.loads(tr._research_access_path(root,split['dataset_fingerprint']).read_text())
    assert marker['experiment_id']==receipt['experiment_id'] and marker['dataset_fingerprint']==split['dataset_fingerprint']
    assert marker['evaluation_ids']==[c['evaluation_id'] for c in expected]
    expected_rows=None; outputs=[]
    for c, old in zip(cells,expected,strict=True):
        assert c['run_id']==old['run_id'] and c['evaluation_id']==old['evaluation_id'] and c['model_artifact_sha256']==old['model_artifact_sha256']
        final=tr.load_final_test_evaluation(root,UUID(c['final_test_id'])); run=tr.load_training_run(root,UUID(c['run_id']))
        assert str(final.run_id)==c['run_id'] and str(final.evaluation_id)==c['evaluation_id'] and final.model_artifact_sha256==run.model_artifact_sha256
        assert final.dataset_fingerprint==split['dataset_fingerprint'] and final.preprocessing_artifact_sha256==run.preprocessing_artifact_sha256
        rows=[(r.source_row,r.row_identity,r.target) for r in final.prediction_rows]
        if expected_rows is None: expected_rows=rows
        assert rows==expected_rows and {r[0] for r in rows}==set(split['role_source_rows']['test'])
        assert len(rows)==final.test_row_count and len(rows)==len(split['role_source_rows']['test'])
        y=np.array([r.target for r in final.prediction_rows]); p=np.array([r.prediction for r in final.prediction_rows]); d=y-p
        mse=float(np.mean(d*d)); metric={'mae':float(np.mean(abs(d))),'mse':mse,'rmse':mse**.5,'r2':float(1-np.sum(d*d)/np.sum((y-y.mean())**2))}
        assert final.metrics==pytest.approx(metric,rel=1e-10,abs=1e-10)
        assert c['test_metrics']==final.metrics
        outputs.append(final.model_dump(mode='json'))
    return outputs,marker


def test_fresh_research_matrix_windows_guard(tmp_path,monkeypatch):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1')
    root=tmp_path/'fresh'
    receipt=prepare_matrix(root,906831)
    jid=receipt['experiment_id']; client=TestClient(app);sid=open_project(client,root)
    action={'session_id':sid,'experiment_id':jid,'confirmed':True}
    marker=tr._research_access_path(root,receipt['split']['dataset_fingerprint'])
    assert not marker.exists()
    denied=client.post('/api/projects/research/final-test',json={**action,'confirmed':False});assert denied.status_code==422 and not marker.exists(),denied.text
    readonly=open_project(client,root,True);assert client.post('/api/projects/research/final-test',json={**action,'session_id':readonly}).status_code==403
    real_predict=tr._predict_persisted_run_normalized
    calls=[]
    def checked_predict(*args,**kwargs):
        access=json.loads(marker.read_text())
        assert access['evaluation_ids']==[c['evaluation_id'] for c in receipt['view']['cells']]
        calls.append(str(args[1].run_id))
        return real_predict(*args,**kwargs)
    monkeypatch.setattr(tr,'_predict_persisted_run_normalized',checked_predict)
    assert client.post('/api/projects/research/final-test',json=action).status_code==202
    view=wait_view(client,sid,jid,final=True)
    finals,access=verify_final(root,receipt,view)
    assert len(calls)==3
    assert client.post('/api/projects/research/final-test',json=action).status_code==422
    assert client.post('/api/projects/analyses/final-test',json={'session_id':sid,'evaluation_id':view['cells'][0]['evaluation_id']}).status_code==422
    assert client.post('/api/projects/research/plans',json={'session_id':sid,'plan':view['job']['request']['plan']}).status_code==422
    assert client.post('/api/projects/training/run',json={'session_id':sid,'model_kind':'linear_regression'}).status_code==422
    sid=open_project(client,root);reopened=require(client.get(f'/api/projects/{sid}/research/plans/{jid}'),200);assert reopened['cells']==view['cells']
    assert require(client.get(f'/api/projects/{sid}/integrity'),200)['status']=='PASS'
    report=client.post('/api/projects/research/export',json={'session_id':sid,'experiment_id':jid});assert report.status_code==200,report.text
    with zipfile.ZipFile(io.BytesIO(report.content)) as z:
        assert z.testzip() is None
        assert json.loads(z.read('final-test-access.json'))==access
        saved=[json.loads(z.read(n)) for n in z.namelist() if n.endswith('/final-test.json')];assert {f['final_test_id'] for f in saved}=={f['final_test_id'] for f in finals}
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            digest,name=line.split('  ',1);assert hashlib.sha256(z.read(name)).hexdigest()==digest
    assert len(calls)==3
    print('RESEARCH',json.dumps({'job_id':jid,'marker':access,'finals':[{'id':f['final_test_id'],'run':f['run_id'],'evaluation':f['evaluation_id'],'rows':f['test_row_count'],'metrics':f['metrics']} for f in finals]},ensure_ascii=False))
    if os.environ.get('RUFLEX_RESTORE_EVIDENCE'):
        out=Path(os.environ['RUFLEX_RESTORE_EVIDENCE']);out.mkdir(parents=True,exist_ok=True)
        (out/'research-local-receipt.json').write_text(json.dumps({'pretest':receipt,'view':view,'marker':access,'finals':finals},indent=2),encoding='utf-8')
        (out/'research-local-report.zip').write_bytes(report.content)


def test_analysis_then_research_boundary(tmp_path,monkeypatch):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1')
    root=tmp_path/'analysis';receipt=prepare_matrix(root,906832,three=False)
    client=TestClient(app);sid=open_project(client,root);jid=receipt['experiment_id'];ev=receipt['view']['cells'][0]['evaluation_id']
    with pytest.raises(tr.TrainingError,match='marker'):
        tr.evaluate_final_test(root,UUID(ev),research_experiment_id=jid)
    payload={'session_id':sid,'evaluation_id':ev}
    result=require(client.post('/api/projects/analyses/final-test',json=payload),201)
    assert require(client.post('/api/projects/analyses/final-test',json=payload),201)==result
    view=require(client.get(f'/api/projects/{sid}/research/plans/{jid}'),200)
    assert view['job']['output']['final_test_state']=='LOCKED_BY_OTHER_EXPERIMENT'
    assert client.post('/api/projects/research/final-test',json={'session_id':sid,'experiment_id':jid,'confirmed':True}).status_code==422
    assert not view['cells'][0]['final_test_id']
    print('Analysis -> Research: saved ordinary result idempotent, Research locked',result['final_test_id'])


def test_partial_matrix_recovers_only_saved_object(tmp_path,monkeypatch):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1')
    jid,before=prepare(tmp_path)
    root=tmp_path/'projects/research-positive';job=re._load(root,jid)
    ids=[c['evaluation_id'] for c in before['cells']]
    tr.record_research_test_access(root,job.request['dataset']['dataset_fingerprint'],ids,str(jid))
    # Model the exact crash window after canonical result write, before the
    # worker can persist the per-cell receipt. One real synthetic TEST only.
    final=tr.evaluate_final_test(root,UUID(ids[0]),research_experiment_id=str(jid))
    path=root/'jobs'/f'{jid}.json';snapshot=path.read_bytes()
    client=TestClient(app);sid=open_project(client,root)
    view=require(client.get(f'/api/projects/{sid}/research/plans/{jid}'),200)
    assert view['job']['output']['final_test_state']=='USED_PARTIAL' and view['interrupted']
    assert [c['final_test_id'] for c in view['cells']]==[str(final.final_test_id),None,None,None]
    assert path.read_bytes()==snapshot
    detail=require(client.get(f'/api/projects/{sid}/research/plans/{jid}/cells/{view["cells"][0]["key"]}'),200)
    assert detail['test']['final_test_id']==str(final.final_test_id)
    assert client.post('/api/projects/research/final-test',json={'session_id':sid,'experiment_id':str(jid),'confirmed':True}).status_code==422
    assert client.post('/api/projects/analyses/final-test',json={'session_id':sid,'evaluation_id':ids[1]}).status_code==422
    assert client.post('/api/projects/training/run',json={'session_id':sid,'model_kind':'linear_regression'}).status_code==422
    assert len([p for p in (root/'analyses/final-tests').glob('*.json') if p.stem!='active-final-test'])==1
    report=client.post('/api/projects/research/export',json={'session_id':sid,'experiment_id':str(jid)});assert report.status_code==200,report.text
    with zipfile.ZipFile(io.BytesIO(report.content)) as z:assert len([n for n in z.namelist() if n.endswith('/final-test.json')])==1
    print('Interrupted receipt:',jid,'USED_PARTIAL, recovered existing canonical final',final.final_test_id)


def wait_job(client,sid,jid):
    states=[];end=time.monotonic()+120
    while time.monotonic()<end:
        job=require(client.get(f'/api/projects/{sid}/evidence/explanation-jobs/{jid}'),200);states.append(job['status'])
        if job['status'] not in {'queued','running'}:return job,states
        time.sleep(.05)
    pytest.fail('Evidence job timed out')


def test_async_writer_conflict_and_recovery(tmp_path,monkeypatch):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1');_,before=prepare(tmp_path);root=tmp_path/'projects/research-positive'
    client=TestClient(app);sid=open_project(client,root)
    run=tr.load_training_run(root,UUID(next(c['run_id'] for c in before['cells'] if c['model_kind']=='flat_neuro_fuzzy')))
    frame=load_dataset_frame(root);sample={n:float(frame.loc[run.prediction_preview[0].source_row,n]) for n in run.feature_columns}
    payload={'session_id':sid,'run_id':str(run.run_id),'sample':sample,'method':'occlusion'}
    ro=open_project(client,root,True);assert client.post('/api/projects/evidence/explanation-jobs',json={**payload,'session_id':ro}).status_code==403
    enter,release=Event(),Event();generate=ej._generate
    def controlled(root,request):
        enter.set();assert release.wait(15);return generate(root,request)
    monkeypatch.setattr(ej,'_generate',controlled)
    try:
        started=require(client.post('/api/projects/evidence/explanation-jobs',json=payload),202)
        assert enter.wait(5)
        running=require(client.get(f'/api/projects/{sid}/evidence/explanation-jobs/{started["job_id"]}'),200);assert running['status']=='running'
        assert client.post('/api/projects/metadata',json={'session_id':sid,'description':'conflict'}).status_code==409
        assert client.post('/api/projects/evidence/explanation-jobs',json=payload).status_code==409
        # Read-only lookup in another session (models response remains live).
        same=require(client.get(f'/api/projects/{ro}/evidence/explanation-jobs'),200);assert sum(j['job_id']==started['job_id'] for j in same)==1
    finally:release.set()
    job,states=wait_job(client,sid,started['job_id']);assert job['status']=='succeeded',job
    result=require(client.get(f'/api/projects/{sid}/evidence/explanations/{job["output"]["explanation_id"]}'),200)
    check=require(client.post('/api/projects/evidence/explanation-check-jobs',json={'session_id':sid,'explanation_id':result['explanation_id']}),202)
    saved,checkstates=wait_job(client,sid,check['job_id']);assert saved['status']=='succeeded',saved
    sid=open_project(client,root);listed=require(client.get(f'/api/projects/{sid}/evidence/explanation-jobs'),200);assert {v['job_id'] for v in listed}=={job['job_id'],saved['job_id']}
    assert require(client.get(f'/api/projects/{sid}/integrity'),200)['status']=='PASS'
    print('Async generation and check, writer 409, exact job IDs reopened:',job['job_id'],saved['job_id'],states,checkstates)


def test_terminal_receipt_refusal_preserves_canonical_output(tmp_path,monkeypatch):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1')
    _,before=prepare(tmp_path);root=tmp_path/'projects/research-positive'
    client=TestClient(app);sid=open_project(client,root)
    run=tr.load_training_run(root,UUID(next(c['run_id'] for c in before['cells'] if c['model_kind']=='flat_neuro_fuzzy')))
    sample={n:0. for n in run.feature_columns}
    prev=require(client.get(f'/api/projects/{sid}/evidence/explanations'),200)
    persist=ej.persist_job;refusals=[];running_bytes=[]
    def fail_terminal(project,job):
        if job.status.value in ('succeeded','failed'):
            path=project/'jobs'/f'{job.job_id}.json'
            refusals.append(job.status.value);running_bytes.append(path.read_bytes())
            error=PermissionError(13,'Injected terminal receipt refusal');error.winerror=5;raise error
        return persist(project,job)
    monkeypatch.setattr(ej,'persist_job',fail_terminal)
    started=require(client.post('/api/projects/evidence/explanation-jobs',json={'session_id':sid,'run_id':str(run.run_id),'sample':sample,'method':'occlusion'}),202)
    view,states=wait_job(client,sid,started['job_id']);assert view['status']=='failed' and 'OUTCOME_UNCERTAIN' in view['error']
    path=root/'jobs'/f'{started["job_id"]}.json';assert refusals==['succeeded','failed'];assert all(b==path.read_bytes() for b in running_bytes)
    assert load_job(root,UUID(started['job_id'])).status.value=='running' and not local_executor.project_active(root)
    saved=require(client.get(f'/api/projects/{sid}/evidence/explanations'),200)
    new=[e for e in saved if e['explanation_id'] not in {p['explanation_id'] for p in prev}]
    assert len(new)==1 and new[0]['run_id']==str(run.run_id) and new[0]['sample']==sample
    assert require(client.get(f'/api/projects/{sid}/evidence/explanation-jobs/{started["job_id"]}'),200)==view
    print('Terminal refusal: last durable RUNNING unchanged, projected uncertainty; canonical result',new[0]['explanation_id'],'saved exactly once')
