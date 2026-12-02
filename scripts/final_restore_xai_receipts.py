"""Compare native sync and actual async receipts on existing synthetic models."""
from pathlib import Path
import sys
import json
import math
import time
import shutil
from fastapi.testclient import TestClient
from ruflex.api.main import app
from final_restore_fixture import require


def compare(sync, async_):
    for key in ('run_id','model_artifact_sha256','sample','family','method','output_space','reference_identity','sample_identity'):
        assert sync[key] == async_[key], key
    assert math.isclose(sync['prediction'],async_['prediction'],rel_tol=1e-7,abs_tol=1e-7)
    a={r['feature']:r['attribution'] for r in sync['attributions']}; b={r['feature']:r['attribution'] for r in async_['attributions']}
    assert a.keys()==b.keys()
    assert all(math.isclose(a[k],b[k],rel_tol=1e-8,abs_tol=1e-8) for k in a)
    return {'attribution_max_abs_delta':max(abs(a[k]-b[k]) for k in a),'prediction_abs_delta':abs(sync['prediction']-async_['prediction'])}


def run(root,output):
    c=TestClient(app); results=[]
    def open_project(path,read_only=False):return require(c.post('/api/projects/open',json={'path':str(path),'read_only':read_only}),200)['session_id']
    def get(sid,suffix):return require(c.get('/api/projects/'+sid+suffix),200)
    def wait(sid,jid):
        statuses=[];end=time.monotonic()+120
        while time.monotonic()<end:
            job=get(sid,'/evidence/explanation-jobs/'+jid);statuses.append(job['status'])
            if job['status'] not in {'queued','running'}:return job,statuses
            time.sleep(.04)
        raise AssertionError('Job did not reach a terminal state')
    for fixture,methods in [('ordinary-history',['occlusion','shap','integrated_gradients','gradient_shap']),('stability',['tree_shap'])]:
        a=root/fixture;b=root/('sync-'+fixture);shutil.copytree(a,b)
        sid=open_project(a);sync_sid=open_project(b)
        run=get(sid,'/training/latest');assert get(sync_sid,'/training/latest')==run
        sample={k:0.0 for k in run['feature_columns']}
        for method in methods:
            payload={'run_id':run['run_id'],'sample':sample,'method':method}
            job=require(c.post('/api/projects/evidence/explanation-jobs',json={**payload,'session_id':sid}),202)
            job,states=wait(sid,job['job_id']);assert job['status']=='succeeded',job
            expl=get(sid,'/evidence/explanations/'+job['output']['explanation_id'])
            check=require(c.post('/api/projects/evidence/explanation-check-jobs',json={'session_id':sid,'explanation_id':expl['explanation_id']}),202)
            check,check_states=wait(sid,check['job_id']);assert check['status']=='succeeded',check
            checked=get(sid,'/evidence/explanation-checks/'+check['output']['check_id']);assert checked['status'] in {'PASSED_AVAILABLE_CHECKS','WARNING'},checked
            sync=require(c.post('/api/projects/evidence/explanations',json={**payload,'session_id':sync_sid}),201)
            delta=compare(sync,expl)
            results.append({'fixture':fixture,'method':method,'job':job,'states':states,'check_job':check,'check_states':check_states,'explanation':expl,'check':checked,'sync_id':sync['explanation_id'],'delta':delta})
            print(method,checked['status'],delta,flush=True)
        assert get(sid,'/integrity')['status']=='PASS'
        sid=open_project(a)
        for r in [r for r in results if r['fixture']==fixture]:
            assert get(sid,'/evidence/explanation-jobs/'+r['job']['job_id'])==r['job']
            assert get(sid,'/evidence/explanation-jobs/'+r['check_job']['job_id'])==r['check_job']
        if fixture=='ordinary-history':
            bad=require(c.post('/api/projects/evidence/explanation-jobs',json={'session_id':sid,'run_id':run['run_id'],'sample':sample,'method':'tree_shap'}),202)
            bad,states=wait(sid,bad['job_id']);assert bad['status']=='failed' and not bad['output'],bad
            print('Incompatible method:',bad['job_id'],bad['error'],flush=True)
    output.write_text(json.dumps(results,indent=2),encoding='utf-8')

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
