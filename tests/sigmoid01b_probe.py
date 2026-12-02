"""Fixed synthetic protocol; run on both base and candidate without a refit of base artifacts."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ruflex.application.projects import ProjectService
from ruflex.application.datasets import (persist_dataset_bytes, inspect_dataset, build_dataset_contract, persist_dataset_contract, run_data_audit, create_split_contract)
from ruflex.application.training import train_model
from ruflex.application.artifacts import ArtifactRef, ArtifactStore
from ruflex.application.model_runtime import predict_persisted_run
from ruanfis.serialization import load_model_bundle

SEEDS=(11,29,47)
TASKS=('regression','binary_classification')
PARAMS=dict(split_seed=31,normalization='standard',max_epochs=20,learning_rate=.01,batch_size=32,patience=8,max_rules=8,validation_fraction=.2,test_fraction=.2)

def frame(task):
    x,z=np.random.default_rng(20261201).normal(size=(2,240))
    y=.8*np.tanh(x)+.3*z+.1*x*z if task=='regression' else (x+.5*z>0).astype(int)
    return pd.DataFrame(dict(x=x,z=z,target=y))

def setup(root,task):
    ProjectService().create(root,name='Synthetic 01B')
    f=frame(task)
    a=persist_dataset_bytes(root,f.to_csv(index=False).encode())
    profile=inspect_dataset(f,source_artifact_sha256=a.sha256)
    contract=build_dataset_contract(profile,target='target',task=task)
    persist_dataset_contract(root,contract,run_data_audit(contract,f),profile)
    split=create_split_contract(root,family='RANDOM',split_seed=31,validation_fraction=.2,test_fraction=.2)
    return f,split

def snapshot(root,run):
    import tempfile
    with ArtifactStore(root).open(ArtifactRef(sha256=run.model_artifact_sha256)) as h, tempfile.TemporaryDirectory() as d:
        p=Path(d)/'model.pt';p.write_bytes(h.read());b=load_model_bundle(p,map_location='cpu')
    return dict(run_id=str(run.run_id),model_spec=run.model_spec,trained_config=b.config,metadata=b.metadata,training_summary=run.training_summary,trajectory=[p.model_dump(mode='json') for p in run.trajectory],validation_metrics=run.validation_metrics,prediction_preview=[r.model_dump(mode='json') for r in run.prediction_preview],state={k:v.detach().tolist() for k,v in b.model.state_dict().items()},test_status=run.split.test_status,external=predict_persisted_run(root,run,np.array([[0.,0.],[1.,-1.],[-1.,1.]])).prediction)

if __name__=='__main__':
    torch.set_num_threads(1)
    out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=True);kind=sys.argv[2]
    result={}
    for task in TASKS:
        root=out/task;f,split=setup(root,task)
        for seed in ((11,) if kind=='gaussian' else (*SEEDS,11)):
            r=train_model(root,model_kind='flat_neuro_fuzzy',training_seed=seed,split_contract_id=str(split.split_id),**PARAMS,**({'membership_kind':kind} if kind!='gaussian' else {}))
            snap=snapshot(root,r)
            snap['train_baseline']=float(((f.loc[split.role_source_rows['validation'],'target']-f.loc[split.role_source_rows['train'],'target'].mean())**2).mean()) if task=='regression' else float((f.loc[split.role_source_rows['validation'],'target']==int(f.loc[split.role_source_rows['train'],'target'].mean()>=.5)).mean())
            key=f'{task}:{seed}'
            if key in result: key+=':repeat'
            result[key]=snap
            (out/'probe.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(key,r.validation_metrics,flush=True)
