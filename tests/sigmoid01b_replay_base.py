"""Reopen baseline product artifacts on the candidate, with fitting disabled."""
import hashlib
import json
import sys
from pathlib import Path
from uuid import UUID
from unittest.mock import patch
import numpy as np
from ruflex.application.training import load_training_run
from ruflex.application.model_runtime import predict_persisted_run
from ruflex.data.datasets import TabularDataset
from ruflex.runtime.builtins import _BuiltinAdapter
from ruflex.application import runtime_training
from sigmoid01b_probe import snapshot

root=Path(sys.argv[1]).resolve()
baseline=json.loads((root/'probe.json').read_text())
def hashes(path):
    return {str(p.relative_to(path)):hashlib.sha256(p.read_bytes()).hexdigest() for p in path.rglob('*') if p.is_file()}

def forbidden(*args,**kwargs):
    raise AssertionError('Fitting or splitting during baseline replay')

for key, expected in baseline.items():
    project=root/key.split(':')[0]; before=hashes(project)
    with patch.object(TabularDataset,'split',forbidden),patch.object(_BuiltinAdapter,'fit',forbidden),patch.object(runtime_training,'train_with_adapter',forbidden):
        run=load_training_run(project,UUID(expected['run_id']))
        actual=snapshot(project,run)
    for k,v in actual.items():
        assert v==expected[k],(key,k)
    assert before==hashes(project)
    print(key, 'PASS exact stored parameters, metrics, state, prediction; project hashes unchanged; fit disabled')
