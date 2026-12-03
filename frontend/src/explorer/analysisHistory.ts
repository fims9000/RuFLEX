import type { LineageGraph, LineageNode, TrainingRun } from "../api";

// History is derived from durable object identities, never from just the latest
// four analysis slots or from labels. An ambiguous/missing relation is not
// guessed: retain the record but mark its binding unavailable.
const analysisKinds = new Set(["evaluation", "calibration", "decision_threshold", "final_test_evaluation"]);
const runRelations = new Set(["evaluated_as", "calibrates_run", "final_test_evaluated_as"]);
const evaluationRelations = new Set(["calibrated_by", "threshold_selected_from", "opened_after_validation_freeze"]);
export type AnalysisHistoryRow = { node: LineageNode; runId: string | null; modelKind: string | null; datasetFingerprint: string | null };

export function savedAnalysisHistory(graph: LineageGraph, runs: ReadonlyArray<Pick<TrainingRun, "run_id" | "model_kind" | "dataset_fingerprint">>, visibleIds: ReadonlySet<string>): AnalysisHistoryRow[] {
  const nodes = new Map(graph.nodes.map(node => [node.id, node]));
  const runIndex = new Map(runs.map(run => [run.run_id, run]));
  const incoming = new Map<string, typeof graph.edges>();
  for (const edge of graph.edges) {
    const edges = incoming.get(edge.target) ?? [];
    edges.push(edge); incoming.set(edge.target, edges);
  }
  const directRuns = (nodeId: string) => (incoming.get(nodeId) ?? []).filter(edge => runRelations.has(edge.relation) && nodes.get(edge.source)?.kind === "training_run").map(edge => nodes.get(edge.source)?.object_id).filter((id): id is string => Boolean(id));
  return graph.nodes.filter(node => analysisKinds.has(node.kind) && node.object_id && !visibleIds.has(node.object_id)).map(node => {
    const evaluationParents = (incoming.get(node.id) ?? []).filter(edge => evaluationRelations.has(edge.relation) && nodes.get(edge.source)?.kind === "evaluation");
    const ids = new Set([...directRuns(node.id), ...evaluationParents.flatMap(edge => directRuns(edge.source))]);
    const runId = ids.size === 1 ? [...ids][0] : null;
    const run = runId ? runIndex.get(runId) : undefined;
    return { node, runId, modelKind: run?.model_kind ?? null, datasetFingerprint: run?.dataset_fingerprint ?? null };
  });
}
