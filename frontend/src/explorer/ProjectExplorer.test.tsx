import { describe, expect, it } from "vitest";
import { assuranceGateSummary, ProjectExplorer } from "./ProjectExplorer";
import "@testing-library/jest-dom/vitest";
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach } from "vitest";
import type { ComponentProps } from "react";
import type { AnalysisEvaluation, DatasetState, FinalTestEvaluation, LineageGraph, LineageNode, TrainingRun } from "../api";
afterEach(cleanup);

describe("assuranceGateSummary", () => {
  it("reports each gate outcome instead of describing passed gates as available", () => {
    expect(
      assuranceGateSummary({
        assurance_id: "assurance-1",
        gates: [
          { key: "dataset", status: "PASS", evidence: [], risk: null },
          { key: "integrity", status: "WARN", evidence: [], risk: null },
          { key: "final-test", status: "FAIL", evidence: [], risk: null },
          { key: "calibration", status: "NOT_AVAILABLE", evidence: [], risk: null },
        ],
        claims: [],
        unresolved_risks: [],
        scientific_note: "",
      }),
    ).toBe("1 passed · 1 warnings · 1 failed · 1 unavailable");
  });

  it("keeps zero outcomes explicit for an empty AssuranceCase", () => {
    expect(
      assuranceGateSummary({
        assurance_id: "assurance-empty",
        gates: [],
        claims: [],
        unresolved_risks: [],
        scientific_note: "",
      }),
    ).toBe("0 passed · 0 warnings · 0 failed · 0 unavailable");
  });
});


describe("saved analysis history", () => {
  const node = (kind: string, id: string): LineageNode => ({ id: `${kind}:${id}`, kind, object_id: id, target: "ANALYSES", label: id, detail: "saved", status: null });
  const runA = node("training_run", "run-A"), runB = node("training_run", "run-B");
  const evaluationA = node("evaluation", "eval-A"), finalA = node("final_test_evaluation", "final-A");
  const evaluationB = node("evaluation", "eval-B"), finalB = node("final_test_evaluation", "final-B");
  const graph: LineageGraph = { schema_version: 1, scientific_note: "", nodes: [runA, runB, evaluationA, finalA, evaluationB, finalB], edges: [
    { source: runA.id, target: evaluationA.id, relation: "evaluated_as" }, { source: runA.id, target: finalA.id, relation: "final_test_evaluated_as" },
    { source: runB.id, target: evaluationB.id, relation: "evaluated_as" }, { source: runB.id, target: finalB.id, relation: "final_test_evaluated_as" },
  ] };
  const run = (id: string, fingerprint: string, kind: string) => ({ run_id: id, dataset_fingerprint: fingerprint, model_kind: kind, trajectory: [] } as unknown as TrainingRun);
  const a = run("run-A", "dataset-A", "decision_tree"), b = run("run-B", "dataset-B", "linear_regression");
  const props: ComponentProps<typeof ProjectExplorer> = {
    projectName: "history", dataset: { contract: { target: "y", dataset_fingerprint: "dataset-B" }, profile: { row_count: 96 } } as unknown as DatasetState,
    fis: null, trainingRun: b, trainingRuns: [a,b], trainingStudy: null, stabilityAnalysis: null, stabilityGatePolicy: null, evaluation: null,
    analysisEvaluation: { evaluation_id: "eval-B", run_id: "run-B", metrics: {} } as unknown as AnalysisEvaluation,
    finalTestEvaluation: { final_test_id: "final-B", run_id: "run-B", test_row_count: 20 } as unknown as FinalTestEvaluation,
    analysisComparison: null, calibrationTransform: null, decisionThreshold: null, sliceAnalysis: null, generalization: null,
    treeEvidence: null, explanation: null, explanationCheck: null, behaviorResult: null, reproducibility: null, exhaustive: null, assurance: null, expertCorrection: null,
    artifacts: [], selected: "ANALYSES", onSelect: () => undefined, lineage: graph, lineageStatus: "loaded",
  };
  it("reconstructs previous results from the saved graph after active pointers have changed", () => {
    render(<ProjectExplorer {...props}/>);
    const history = screen.getByTestId("previous-analysis-history");
    const rows = within(history).getAllByTestId("previous-analysis-entry");
    expect(rows.map(row => row.getAttribute("data-analysis-id"))).toEqual(["eval-A", "final-A"]);
    for (const row of rows) {
      expect(row).toHaveAttribute("data-run-id", "run-A");
      expect(row).toHaveAttribute("data-model-kind", "decision_tree");
      expect(row).toHaveAttribute("data-dataset-fingerprint", "dataset-A");
    }
  });
  it("does not represent an unreadable history as a verified empty history", () => {
    render(<ProjectExplorer {...props} lineageStatus="error" lineageError="failed to load"/>);
    expect(screen.getByTestId("analysis-history-error")).toHaveTextContent("failed to load");
    expect(screen.queryByTestId("previous-analysis-history")).toBeNull();
  });
});
