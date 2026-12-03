"""Fresh disposable frozen research matrix for restore acceptance (no TEST)."""
from pathlib import Path
import json
import time
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from ruflex.api.main import app
from ruflex.application import training as tr


def require(response, status):
    assert response.status_code == status, response.text
    return response.json()


def prepare_matrix(root: Path, seed: int, *, three=True):
    client = TestClient(app)
    sid = require(client.post('/api/projects', json={'path':str(root), 'name':'Disposable restore matrix'}),201)['session_id']
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2,2,(75,4))
    frame = pd.DataFrame(x,columns=['x1','x2','x3','x4'])
    frame['y'] = x[:,0]*x[:,1] + 0.6*x[:,2] - x[:,3] + rng.normal(0,.1,len(x))
    require(client.post('/api/projects/dataset/confirm',json={'session_id':sid,'csv_text':frame.to_csv(index=False),'target':'y','task':'regression','id_columns':[]}),200)
    split = require(client.post('/api/projects/dataset/splits',json={'session_id':sid,'family':'RANDOM','split_seed':19,'validation_fraction':.2,'test_fraction':.2}),201)
    variants = [{'name':'Linear','model_kind':'linear_regression','seeds':[17]}]
    if three:
        variants += [{'name':'Flat ANFIS','model_kind':'flat_neuro_fuzzy','seeds':[17],'max_epochs':3,'patience':3,'max_rules':4,'batch_size':16},
                     {'name':'Deep two stages','model_kind':'deep_fuzzy_feature_learning','seeds':[17],'max_epochs':3,'patience':3,'max_rules':4,'batch_size':16,'hidden_stages':2,'decision_input_mode':'raw_and_all_stages'}]
    plan={'name':'Restore independent TEST','split_id':split['split_id'],'normalization':'standard','variants':variants}
    job=require(client.post('/api/projects/research/plans',json={'session_id':sid,'plan':plan}),201)
    jid=job['job_id']; action={'session_id':sid,'experiment_id':jid}
    require(client.post('/api/projects/research/start',json=action),202)
    view=wait_view(client,sid,jid,final=False)
    assert len(view['cells'])==len(variants) and all(c['status']=='SUCCEEDED' and c['evaluation_id'] and not c['final_test_id'] for c in view['cells']),view
    assert not tr._research_access_path(root,split['dataset_fingerprint']).exists()
    assert not list((root/'analyses/final-tests').glob('*.json'))
    return {'experiment_id':jid,'view':view,'split':split,'synthetic_seed':seed}


def wait_view(client,sid,jid,*,final):
    end=time.monotonic()+120
    while time.monotonic()<end:
        v=require(client.get(f'/api/projects/{sid}/research/plans/{jid}'),200)
        state=v['job']['output'].get('final_test_state')
        if not v['active'] and (state in {'USED','USED_PARTIAL'} if final else v['job']['status'] in {'succeeded','failed'}):
            return v
        time.sleep(.05)
    raise AssertionError('Research job timed out')


if __name__=='__main__':
    if sys.argv[1]=='--verify':
        import hashlib, zipfile
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
        from test_final_restore_routes import verify_final
        root=Path(sys.argv[2]); evidence=Path(sys.argv[3])
        receipt=json.loads((evidence/'matrix-before.json').read_text(encoding='utf-8'))
        view=json.loads((evidence/'research-final.json').read_text(encoding='utf-8'))
        finals,marker=verify_final(root,receipt,view)
        with zipfile.ZipFile(evidence/'research-report.zip') as archive:
            assert archive.testzip() is None
            assert json.loads(archive.read('final-test-access.json'))==marker
            saved=[json.loads(archive.read(n)) for n in archive.namelist() if n.endswith('/final-test.json')]
            assert sorted(saved,key=lambda f:f['final_test_id'])==sorted(finals,key=lambda f:f['final_test_id'])
            for line in archive.read('SHA256SUMS.txt').decode().splitlines():
                sha,name=line.split('  ',1);assert hashlib.sha256(archive.read(name)).hexdigest()==sha
        result={'marker':marker,'finals':finals,'prediction_count':sum(f['test_row_count'] for f in finals),'report_sha256':hashlib.sha256((evidence/'research-report.zip').read_bytes()).hexdigest()}
        (evidence/'research-verified.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('Saved TEST predictions and metrics independently verified; export hashes match.')
    else:
        root=Path(sys.argv[1]); receipt=Path(sys.argv[2]);seed=int(sys.argv[3])
        receipt.write_text(json.dumps(prepare_matrix(root,seed),indent=2),encoding='utf-8')
        print('Fresh independent frozen matrix prepared; TEST locked.')
