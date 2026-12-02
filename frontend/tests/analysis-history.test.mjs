import test from 'node:test';
import assert from 'node:assert/strict';
import { savedAnalysisHistory } from '../src/explorer/analysisHistory.ts';
const node = (kind, id) => ({ id: `${kind}:${id}`, kind, object_id: id, target: 'ANALYSES', label: id, detail: '', status: null });
const edge = (source,target,relation) => ({ source:source.id,target:target.id,relation });
const old = node('training_run','old'), current = node('training_run','current');
const ev = node('evaluation','old-eval'), cal = node('calibration','old-cal'), th = node('decision_threshold','old-th'), fin = node('final_test_evaluation','old-fin');
const next = node('evaluation','new-eval'), nextFin = node('final_test_evaluation','new-fin');
const graph = {schema_version:1,scientific_note:'',nodes:[old,current,ev,cal,th,fin,next,nextFin],edges:[edge(old,ev,'evaluated_as'),edge(old,cal,'calibrates_run'),edge(ev,cal,'calibrated_by'),edge(ev,th,'threshold_selected_from'),edge(cal,th,'uses_calibration'),edge(old,fin,'final_test_evaluated_as'),edge(ev,fin,'opened_after_validation_freeze'),edge(th,fin,'applied_threshold'),edge(current,next,'evaluated_as'),edge(current,nextFin,'final_test_evaluated_as'),edge(next,nextFin,'opened_after_validation_freeze')]};
const runs=[{run_id:'old',model_kind:'decision_tree',dataset_fingerprint:'dataset-A'},{run_id:'current',model_kind:'linear_regression',dataset_fingerprint:'dataset-B'}];
test('all four previous records survive replacing every active analysis slot and reconstruct from saved graph',()=>{
  const rows=savedAnalysisHistory(JSON.parse(JSON.stringify(graph)),runs,new Set(['new-eval','new-fin']));
  assert.deepEqual(rows.map(r=>r.node.object_id),['old-eval','old-cal','old-th','old-fin']);
  assert.ok(rows.every(r=>r.runId==='old'&&r.modelKind==='decision_tree'&&r.datasetFingerprint==='dataset-A'));
});
test('same-run noncurrent evaluations remain history and active objects are not duplicated',()=>{
  const rows=savedAnalysisHistory(graph,runs,new Set(['old-eval','old-fin']));
  assert.deepEqual(rows.map(r=>r.node.object_id),['old-cal','old-th','new-eval','new-fin']);
  assert.equal(rows.at(-1).datasetFingerprint,'dataset-B');
});
test('conflicting direct and evaluation parent is not guessed',()=>{
  const rows=savedAnalysisHistory({...graph,edges:[...graph.edges,edge(next,fin,'opened_after_validation_freeze')]},runs,new Set());
  assert.equal(rows.find(r=>r.node===fin).runId,null);
  assert.equal(rows.find(r=>r.node===fin).datasetFingerprint,null);
});
test('missing run identity retains saved record without falsely labeling it current',()=>{
  const rows=savedAnalysisHistory({...graph,edges:graph.edges.filter(e=>e.target!==th.id)},runs,new Set());
  assert.equal(rows.find(r=>r.node===th).runId,null);
  const absent=savedAnalysisHistory(graph,[runs[1]],new Set()).find(r=>r.node===ev);
  assert.equal(absent.runId,'old'); assert.equal(absent.modelKind,null); assert.equal(absent.datasetFingerprint,null);
});
