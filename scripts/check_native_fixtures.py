"""Prepare only disposable synthetic inputs for the existing native START suites.
No scientific research material or historical experiment is run or rewritten.
"""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from ruflex.api.main import app
from ruflex.application.training import train_model
from final_restore_fixture import prepare_matrix, require
from pr01_close_fixtures import prepare


def ordinary(root, kind):
    c=TestClient(app)
    sid=require(c.post('/api/projects',json={'path':str(root),'name':'Disposable native regression fixture'}),201)['session_id']
    rng=np.random.default_rng(70231)
    x=rng.uniform(-2,2,(60,4));frame=pd.DataFrame(x,columns=['x1','x2','x3','x4']);frame['y']=x[:,0]*x[:,1]+x[:,2]-x[:,3]
    require(c.post('/api/projects/dataset/confirm',json={'session_id':sid,'csv_text':frame.to_csv(index=False),'task':'regression','target':'y','id_columns':[]}),200)
    run=train_model(root,model_kind=kind,seed=17,max_epochs=4,max_rules=4,batch_size=16,max_depth=3,patience=3)
    assert run.split.test_status=='LOCKED_NOT_EVALUATED'
    closed=c.post('/api/projects/close',json={'session_id':sid}); assert closed.status_code==204,closed.text
    return run.run_id


def prepare_native(work, name):
    work.mkdir(parents=True,exist_ok=False);(work/'projects').mkdir();(work/'evidence').mkdir()
    if name=='close':
        prepare(work)
    elif name=='parity':
        before=work/'fixture-before';jid,_=prepare(before)
        shutil.copytree(before/'projects/research-positive',work/'projects/research')
        (before/'close-fixture.json').write_text(json.dumps({'job_id':str(jid)}),encoding='utf-8')
        ordinary(work/'projects/ordinary-history','flat_neuro_fuzzy');ordinary(work/'projects/parity-tree','decision_tree')
    elif name=='restore':
        for n,k in [('ordinary-history','flat_neuro_fuzzy'),('stability','decision_tree')]:
            p=work/'projects'/n;ordinary(p,k);shutil.copytree(p,work/'projects'/('sync-'+n))
        matrix=prepare_matrix(work/'projects/restore-matrix',906831)
        (work/'evidence/matrix-before.json').write_text(json.dumps(matrix,indent=2),encoding='utf-8')
    else:raise ValueError(name)
    print('Prepared disposable native fixture',name,flush=True)

if __name__=='__main__':prepare_native(Path(sys.argv[1]),sys.argv[2])
