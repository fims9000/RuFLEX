"""Real API and persisted lineage for two disposable synthetic datasets.
No historical dataset, model, or experiment is loaded.
"""
import json
from fastapi.testclient import TestClient
from ruflex.api.main import app


def test_saved_analysis_history_survives_replacing_active_dataset_and_reopen(tmp_path):
    client = TestClient(app)
    root = tmp_path / 'history'
    created = client.post('/api/projects', json={'path': str(root), 'name': 'Synthetic history'})
    assert created.status_code == 201, created.text
    sid = created.json()['session_id']

    def post(route, expected=201, **payload):
        r = client.post('/api/projects/' + route, json={'session_id': sid, **payload})
        assert r.status_code == expected, r.text
        return r.json()

    def get(route):
        r = client.get(f'/api/projects/{sid}/{route}')
        assert r.status_code == 200, r.text
        return r.json()

    def make_dataset(task, csv):
        return post('dataset/confirm', expected=200, csv_text=csv, target='target', task=task, id_columns=[])['contract']

    old_dataset = make_dataset('binary_classification', 'x,z,target\n' + '\n'.join(f'{i},{i%5},{int(i%7>2)}' for i in range(96)))
    old = post('training/run', model_kind='decision_tree', seed=71, max_depth=3)
    oe = post('analyses/evaluations', run_id=old['run_id'])
    oc = post('analyses/calibrations', evaluation_id=oe['evaluation_id'])
    ot = post('analyses/thresholds', evaluation_id=oe['evaluation_id'], calibration_id=oc['calibration_id'], objective='f1')
    of = post('analyses/final-test', evaluation_id=oe['evaluation_id'], threshold_id=ot['threshold_id'], calibration_id=oc['calibration_id'])
    assert of['run_id'] == old['run_id'] and of['dataset_fingerprint'] == old_dataset['dataset_fingerprint']
    new_dataset = make_dataset('regression', 'x,z,target\n' + '\n'.join(f'{i},{i%11},{2*i+3}' for i in range(100,196)))
    assert new_dataset['dataset_fingerprint'] != old_dataset['dataset_fingerprint']
    new = post('training/run', model_kind='linear_regression', seed=71)
    assert new['split']['test_status'] == 'LOCKED_NOT_EVALUATED'
    ne = post('analyses/evaluations', run_id=new['run_id'])
    assert ne['dataset_fingerprint'] == new_dataset['dataset_fingerprint']
    nf = post('analyses/final-test', evaluation_id=ne['evaluation_id'])
    assert nf['threshold_id'] is None and nf['run_id'] == new['run_id']
    assert nf['dataset_fingerprint'] == new_dataset['dataset_fingerprint']
    assert nf['final_test_id'] != of['final_test_id']

    def verify():
        for route, value in [('evaluations/'+oe['evaluation_id'], oe), ('calibrations/'+oc['calibration_id'], oc), ('thresholds/'+ot['threshold_id'], ot), ('final-test/'+of['final_test_id'], of), ('evaluations/'+ne['evaluation_id'], ne), ('final-test/'+nf['final_test_id'], nf)]:
            assert get('analyses/'+route) == value
        assert get('analyses/final-test/latest') == nf
        assert get('dataset')['contract'] == new_dataset
        for run in (old, new):
            assert get('training/runs/'+run['run_id']) == run
        runs = get('training/runs')
        assert {r['run_id'] for r in runs} == {old['run_id'], new['run_id']}
        graph = get('lineage')
        nodes = {n['object_id']: n['id'] for n in graph['nodes'] if n['object_id']}
        edges = {(e['source'], e['target'], e['relation']) for e in graph['edges']}
        for src, dst, relation in [(old['run_id'], oe['evaluation_id'], 'evaluated_as'), (old['run_id'], oc['calibration_id'], 'calibrates_run'), (oe['evaluation_id'], ot['threshold_id'], 'threshold_selected_from'), (old['run_id'], of['final_test_id'], 'final_test_evaluated_as'), (new['run_id'], ne['evaluation_id'], 'evaluated_as'), (new['run_id'], nf['final_test_id'], 'final_test_evaluated_as')]:
            assert (nodes[src], nodes[dst], relation) in edges
        return graph, runs

    before = verify()
    assert client.post('/api/projects/close', json={'session_id': sid}).status_code == 204
    reopened = client.post('/api/projects/open', json={'path': str(root), 'read_only': True})
    assert reopened.status_code == 200, reopened.text
    sid = reopened.json()['session_id']
    after = verify()
    assert before == after
    # Read-only reopen must leave every historical identity exactly unchanged.
    print(json.dumps({'old_run': old['run_id'], 'old_dataset': old_dataset['dataset_fingerprint'], 'old_evaluation': oe['evaluation_id'], 'old_calibration': oc['calibration_id'], 'old_threshold': ot['threshold_id'], 'old_final': of['final_test_id'], 'new_run': new['run_id'], 'new_dataset': new_dataset['dataset_fingerprint'], 'new_evaluation': ne['evaluation_id'], 'new_final': nf['final_test_id'], 'reopen_exact': True}, sort_keys=True))
