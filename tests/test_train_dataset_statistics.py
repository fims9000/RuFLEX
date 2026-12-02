"""Read-only TRAIN descriptions; no new splits, fit, or held-out aggregation."""
import io
import json
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ruflex.api.main import app
from ruflex.application.artifacts import ArtifactRef, ArtifactStore
from ruflex.application.dataset_statistics import _describe
from ruflex.application.datasets import create_split_contract, load_dataset_contract, row_identity
from ruflex.data.datasets import TabularDataset
from test_external_prediction import create_model, original_state


def read(client, session, **params):
    return client.get(f'/api/projects/{session}/dataset/statistics', params={k:str(v) for k,v in params.items()})


def forbid_fit(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail('TRAIN description must not fit, evaluate, or split')
    monkeypatch.setattr(TabularDataset, 'split', fail)
    from ruflex.application import training, runtime_training
    monkeypatch.setattr(training, 'train_model', fail)
    monkeypatch.setattr(training, 'evaluate_final_test', fail)
    monkeypatch.setattr(runtime_training, 'train_with_adapter', fail)
    from ruflex.runtime.builtins import _BuiltinAdapter
    monkeypatch.setattr(_BuiltinAdapter, 'fit', fail)


def test_temporal_train_only_statistics_and_correlation(tmp_path, monkeypatch):
    client = TestClient(app)
    root = tmp_path/'project'
    session = client.post('/api/projects', json={'path':str(root),'name':'TRAIN stats'}).json()['session_id']
    # Extreme held-out values and missingness cannot enter TRAIN statistics.
    frame = pd.DataFrame({'time':range(15), 'a':[0,1,2,3,np.nan,5,6,7,8,1e6,2e6,3e6,4e6,5e6,6e6],
        'b':[0,2,4,6,8,10,12,np.nan,16,-1e7,-2e7,-3e7,-4e7,-5e7,-6e7],
        'constant':[4]*9+[1e4]*6, 'category':['a','b',None]*3+['HELD_OUT']*6,
        'target':range(15)})
    confirmed = client.post('/api/projects/dataset/confirm',json={'session_id':session,'csv_text':frame.to_csv(index=False),
        'target':'target','task':'regression','id_columns':['time']})
    assert confirmed.status_code==200, confirmed.text
    split = create_split_contract(root, family='TEMPORAL',split_seed=12,time_column='time')
    assert split.role_source_rows['train']==list(range(9))
    before=original_state(root)
    forbid_fit(monkeypatch)
    response=read(client,session,split_id=split.split_id)
    assert response.status_code==200,response.text
    data=response.json()
    assert data['scope']=='TRAIN' and data['row_count']==9
    assert data['train_identity_hash']==split.role_identity_hashes['train']
    assert data['split_identity']==split.split_identity and data['run_id'] is None
    stats={f['name']:f for f in data['features']}
    assert set(stats)=={'a','b','constant','category'}
    assert stats['category']['missing_count']==3 and stats['category']['unique_count']==2
    assert stats['category']['numeric'] is False and stats['category']['mean'] is None
    assert stats['a']['missing_count']==1 and stats['b']['missing_count']==1
    train=frame.iloc[:9]
    for col in ('a','b','constant'):
        s=train[col].dropna()
        for key,value in [('mean',s.mean()),('std',s.std(ddof=1)),('minimum',s.min()),('q1',s.quantile(.25)),('median',s.median()),('q3',s.quantile(.75)),('maximum',s.max())]:
            assert stats[col][key]==pytest.approx(value)
    assert data['numeric_columns']==['a','b','constant']
    assert data['correlation'][0][1]==pytest.approx(1.)
    assert data['correlation'][2]==[None,None,None]
    assert data['pair_counts']==[[8,7,8],[7,8,8],[8,8,9]]
    assert original_state(root)==before
    print('TRAIN_STATS_JSON='+json.dumps(data))
    assert read(client,session).status_code==422
    assert read(client,session,run_id=uuid4(),split_id=split.split_id).status_code==422
    assert read(client,session,split_id=uuid4()).status_code==404
    assert read(client,session,run_id=uuid4()).status_code==404
    path=root/'data'/'splits'/f'{split.split_id}.json'
    corrupt=json.loads(path.read_text());corrupt['split_identity']='0'*64;path.write_text(json.dumps(corrupt))
    assert read(client,session,split_id=split.split_id).status_code==422


@pytest.mark.parametrize('explicit',[True,False])
def test_saved_model_uses_exact_fitted_train_rows(tmp_path, monkeypatch, explicit):
    client,root,session,run,source=create_model(tmp_path,explicit=explicit,categorical=True)
    with ArtifactStore(root).open(ArtifactRef(sha256=run.preprocessing_artifact_sha256)) as stream:
        frozen=json.load(stream)
    raw=pd.read_csv(io.StringIO(source));contract=load_dataset_contract(root)
    ids=set(frozen['fit_case_identities'])
    expected=raw.loc[[i for i in raw.index if row_identity(contract.dataset_fingerprint,i) in ids]]
    before=original_state(root)
    forbid_fit(monkeypatch)
    response=read(client,session,run_id=run.run_id)
    assert response.status_code==200,response.text
    data=response.json()
    assert data['row_count']==len(expected)==run.split.train_count
    assert data['run_id']==str(run.run_id) and data['split_identity']==run.split.split_identity
    stats={f['name']:f for f in data['features']}
    assert stats['x']['mean']==pytest.approx(expected.x.mean())
    assert stats['z']['missing_count']==int(expected.z.isna().sum())
    assert stats['x']['missing_count']==int(expected.x.isna().sum())
    assert data['correlation']==[[1.0]]
    assert original_state(root)==before
    # Same result after closing and reopening read-only; no mutation.
    client.post('/api/projects/close',json={'session_id':session})
    reopened=client.post('/api/projects/open',json={'path':str(root),'read_only':True})
    assert reopened.status_code==200,reopened.text
    assert read(client,reopened.json()['session_id'],run_id=run.run_id).json()==data
    print('RUN_STATS_JSON='+json.dumps({'explicit':explicit,**data}))


def test_empty_non_numeric_constant_infinite_and_insufficient_pairs():
    features,names,corr,counts=_describe(pd.DataFrame({'only':[np.inf,1.,np.nan], 'empty':[np.nan]*3,'str':['one',None,'two']}))
    assert names==['only','empty'] and corr==[[None,None],[None,None]] and counts==[[1,0],[0,0]]
    assert features[0].nonfinite_count==1 and features[0].missing_count==1 and features[0].std is None
    assert features[1].mean is None and features[2].unique_count==2
    _,names,corr,counts=_describe(pd.DataFrame({'str':['a','b']}))
    assert (names,corr,counts)==([],[],[])
