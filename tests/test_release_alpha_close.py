"""Targeted release-scope guards on actual persisted objects and local executor."""
import sys
import time
from pathlib import Path
from threading import Event
from uuid import uuid4

from fastapi.testclient import TestClient
from ruflex.api.main import app
from ruflex.application.execution import local_executor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pr01_close_fixtures import prepare


def test_active_writer_guard(tmp_path, monkeypatch):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1')
    client = TestClient(app)
    root = tmp_path/'guard'
    create = client.post('/api/projects',json={'path':str(root),'name':'Close guard'})
    assert create.status_code == 201, create.text
    sid = create.json()['session_id']
    original = (root/'project.yaml').read_bytes()
    entered, finish = Event(), Event()
    def operation():
        entered.set()
        assert finish.wait(20)
    job_id = uuid4()
    assert local_executor.submit(project_root=root,job_id=job_id,operation=operation)
    try:
        assert entered.wait(5)
        refused = client.post('/api/projects/metadata',json={'session_id':sid,'description':'conflict'})
        assert refused.status_code == 409, refused.text
        assert refused.json()['code'] == 'PROJECT_BUSY', refused.text
        assert (root/'project.yaml').read_bytes() == original
        print('GREEN actual active executor: HTTP 409, project.yaml unchanged')
        # Unrestricted legacy API on the disposable project: same active worker, accepted mutation.
        monkeypatch.delenv('RUFLEX_WINDOWS_ALPHA')
        red = client.post('/api/projects/metadata',json={'session_id':sid,'description':'unguarded'})
        assert red.status_code == 200 and (root/'project.yaml').read_bytes() != original
        print('RED guard disabled: HTTP 200, project.yaml changed')
    finally:
        finish.set()
        deadline=time.monotonic()+5
        while local_executor.is_active(project_root=root,job_id=job_id) and time.monotonic()<deadline:
            time.sleep(.05)
    assert not local_executor.project_active(root)
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1')
    accepted=client.post('/api/projects/metadata',json={'session_id':sid,'description':'completed'})
    assert accepted.status_code == 200, accepted.text
    assert client.get(f'/api/projects/{sid}/integrity').json()['status']=='PASS'
    print('GREEN idle: HTTP 200, integrity PASS')


def test_saved_negative_fixtures(tmp_path, monkeypatch):
    monkeypatch.setenv('RUFLEX_WINDOWS_ALPHA','1')
    job_id, view = prepare(tmp_path)
    client = TestClient(app)
    def open_project(suffix):
        response=client.post('/api/projects/open',json={'path':str(tmp_path/'projects'/('research-'+suffix))})
        assert response.status_code==200,response.text
        return response.json()['session_id']
    sid=open_project('positive')
    positive=client.get(f'/api/projects/{sid}/research/plans/{job_id}')
    assert positive.status_code==200,positive.text
    assert positive.json()['validation_result_status']=='SUCCEEDED'
    assert client.get(f'/api/projects/{sid}/integrity').json()['status']=='PASS'
    print('Positive saved four-fit fixture: 200, integrity PASS')
    sid=open_project('swap')
    swap=client.get(f'/api/projects/{sid}/research/plans/{job_id}')
    assert swap.status_code==422,swap.text
    assert client.get(f'/api/projects/{sid}/integrity').json()['status']=='FAIL'
    assert client.post('/api/projects/research/export',json={'session_id':sid,'experiment_id':str(job_id)}).status_code==422
    print('R01 same-kind seed swap: view/export HTTP 422, integrity FAIL')
    sid=open_project('interrupted')
    interrupted=client.get(f'/api/projects/{sid}/research/plans/{job_id}').json()
    assert interrupted['job']['output']['final_test_state']=='USED_PARTIAL' and interrupted['interrupted']
    assert all(c['final_test_id'] is None for c in interrupted['cells'])
    print('R02 marker only: USED_PARTIAL, interrupted, no evaluation')
    sid=open_project('partial')
    partial=client.get(f'/api/projects/{sid}/research/plans/{job_id}').json()
    assert partial['job']['status']=='succeeded' and partial['validation_result_status']=='PARTIAL'
    print('Partial comparison fixture: validation_result_status PARTIAL, saved fits retained')
    sid=open_project('damaged')
    run_id=view['cells'][0]['run_id']
    assert client.get(f'/api/projects/{sid}/training/runs/{run_id}').status_code==422
    assert client.get(f'/api/projects/{sid}/research/plans/{job_id}').status_code==422
    assert client.get(f'/api/projects/{sid}/integrity').json()['status']=='FAIL'
    print('Damaged blob: 422 run and Research, integrity FAIL')
    # Restored POSTs reach typed validation and original negative guards;
    # actual positive operations are tested in the restore suite.
    sid=open_project('positive')
    for endpoint in ('research/final-test','evidence/explanation-jobs','evidence/explanation-check-jobs'):
        r=client.post('/api/projects/'+endpoint,json={'session_id':sid})
        assert r.status_code==422,r.text
    assert client.post('/api/projects/research/final-test',json={'session_id':sid,'experiment_id':str(job_id),'confirmed':False}).status_code==422
    sid=open_project('swap')
    assert client.post('/api/projects/research/final-test',json={'session_id':sid,'experiment_id':str(job_id),'confirmed':True}).status_code==422
    sid=open_project('interrupted')
    assert client.post('/api/projects/research/final-test',json={'session_id':sid,'experiment_id':str(job_id),'confirmed':True}).status_code==422
    print('Restored routes: typed validation, unconfirmed, swapped, and interrupted TEST fail closed')
    # Analysis TEST now goes through typed request validation, not an unconditional 403.
    assert client.post('/api/projects/analyses/final-test',json={'session_id':sid}).status_code==422
    sid=open_project('interrupted')
    response=client.post('/api/projects/analyses/final-test',json={'session_id':sid,'evaluation_id':view['cells'][0]['evaluation_id']})
    assert response.status_code==422,response.text
    assert client.get(f'/api/projects/{sid}/analyses/final-test/latest').status_code==409
    print('Research access marker blocks direct Analysis TEST; latest state is not falsely closed')
    # A separate saved experiment on the same fingerprint cannot inherit
    # the first experiment's TEST access. This copies only a disposable plan.
    from ruflex.application import research
    from ruflex.application.jobs import persist_job
    root=tmp_path/'projects/research-interrupted'
    original=research._load(root,job_id)
    other=original.model_copy(deep=True,update={'job_id':uuid4()})
    other.output.pop('final_test_state',None)
    other.output.pop('final_test_count',None)
    persist_job(root,other)
    response=client.get(f'/api/projects/{sid}/research/plans/{other.job_id}')
    assert response.status_code==200,response.text
    assert response.json()['job']['output']['final_test_state']=='LOCKED_BY_OTHER_EXPERIMENT'
    assert client.post('/api/projects/research/final-test',json={'session_id':sid,'experiment_id':str(other.job_id),'confirmed':True}).status_code==422
    print('Foreign experiment: LOCKED_BY_OTHER_EXPERIMENT, TEST refused')
