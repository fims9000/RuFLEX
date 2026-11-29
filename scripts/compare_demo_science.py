"""Compare two independent runs of the repository's synthetic regression demo."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from ruflex._paths import filesystem_path


def read(folder, name):
    return json.loads((folder / (name + '.json')).read_bytes())


def state(folder, digest):
    path = folder / 'project' / 'artifacts' / 'sha256' / digest[:2] / digest
    assert sha256(path.read_bytes()).hexdigest() == digest
    tensors = torch.load(path, weights_only=True, map_location='cpu')['state_dict']
    return {key: (str(t.dtype), list(t.shape), sha256(t.contiguous().numpy().tobytes()).hexdigest())
            for key, t in tensors.items()}


def equal(a, b, label):
    assert a == b, label
    print('MATCH', label)


def compare(left, right):
    left = filesystem_path(left.resolve())
    right = filesystem_path(right.resolve())
    lr, rr = read(left, 'receipt'), read(right, 'receipt')
    assert lr['project_id'] != rr['project_id']
    print('Independent projects', lr['project_id'], rr['project_id'])
    equal((left / 'regression.csv').read_bytes(), (right / 'regression.csv').read_bytes(), 'CSV bytes')
    for field in ('csv_sha256', 'split_identity', 'preprocessing_sha256', 'validation_rows', 'changed_tensors'):
        equal(lr[field], rr[field], field)
    a, b = read(left, 'source-run'), read(right, 'source-run')
    for field in ('model_spec', 'declared_training_config', 'normalization', 'trajectory', 'training_summary',
                  'validation_metrics', 'prediction_preview'):
        equal(a[field], b[field], 'original ' + field)
    equal(state(left, a['model_artifact_sha256']), state(right, b['model_artifact_sha256']), 'original complete tensor state')
    assert a['evaluation_split'] == b['evaluation_split'] == 'validation'
    assert a['split']['test_status'] == b['split']['test_status'] == 'LOCKED_NOT_EVALUATED'
    for index, tag in enumerate(('A', 'B')):
        ja, jb = (read(d, 'job-' + tag)['expert_training_progress'] for d in (left, right))
        for field in ('effective_config', 'history', 'summary'):
            equal(ja[field], jb[field], tag + ' ' + field)
        va, vb = (read(d, 'validation-' + tag) for d in (left, right))
        for field in ('case_ids', 'targets', 'base_predictions', 'final_predictions', 'base_metrics', 'final_metrics'):
            equal(va[field], vb[field], tag + ' validation ' + field)
        ta = state(left, lr['stages'][index]['model_sha256'])
        tb = state(right, rr['stages'][index]['model_sha256'])
        equal(ta, tb, tag + ' complete tensor state, ' + str(len(ta)) + ' entries')
    equal(read(left, 'comparison')['native_changes'], read(right, 'comparison')['native_changes'], 'exact native comparison A/B')
    print('PASS; TEST remained locked')


if __name__ == '__main__':
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
