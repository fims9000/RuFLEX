import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import type { ButtonHTMLAttributes } from "react";
import { ExpertRevision, ExpertRevisionComparison as Result, ProductApiError, studioApi } from "../../api";
import { ExpertRevisionComparison } from "./ExpertRevisionComparison";

vi.mock("../../components/StudioPrimitives", () => ({
  Button: (props: ButtonHTMLAttributes<HTMLButtonElement>) => <button {...props} />,
}));
const sha = (s: string) => s.repeat(64);
const pre = sha("f"), structure = sha("e");
const makeRevision = (revision_id: string, model_sha256: string): ExpertRevision => ({
  schema_version: 1, source_run_id: "run", source_model_sha256: sha("0"), preprocessing_sha256: pre, split_identity: "split",
  revision_id, model_sha256, parent_revision_id: null, fine_tuning_epochs: null, rules: [],
});
const revisions = [makeRevision("a", sha("a")), makeRevision("b", sha("b")), makeRevision("c", sha("c"))];
const context = {session: "session", runId: "run", preprocessingSha: pre, revisions};
const summary = (revision_id: string) => ({revision_id,
  model_sha256: revisions.find(r => r.revision_id === revision_id)!.model_sha256,
  preprocessing_sha256: pre, structure_sha256: structure, rules_sha256: sha("d"), mandatory_bounds_sha256: sha("1")});
function result(a: string, b: string, run = "run"): Result {
  return {schema_version: 1, source_run_id: run, baseline: summary(a), candidate: summary(b),
    mandatory_bounds: {added: [], removed: [], modified: []}, native_changes: [], scope: "exact"};
}
function open() { fireEvent.click(screen.getByText(/Compare two saved expert versions|Сравнить две сохранённые экспертные версии/)); }
const baseline = () => screen.getByRole("combobox", {name: /Baseline version|Базовая версия/});
const candidate = () => screen.getByRole("combobox", {name: /Candidate version|Сравниваемая версия/});
const button = () => screen.getByRole("button", {name: /Compare selected versions|Сравнить выбранные версии/});
const shown = () => screen.queryByTestId("expert-revision-comparison-result");
function select(a: string, b: string) {
  fireEvent.change(baseline(), {target: {value: a}});
  fireEvent.change(candidate(), {target: {value: b}});
}
afterEach(() => {cleanup(); vi.restoreAllMocks();});

it("requires explicit saved IDs, supports same ID and does not select latest", async () => {
  const api = vi.spyOn(studioApi, "compareExpertRevisions").mockResolvedValue(result("a", "a"));
  render(<ExpertRevisionComparison {...context} />); open();
  expect(baseline()).toHaveValue(""); expect(candidate()).toHaveValue("");
  expect(api).not.toHaveBeenCalled();
  fireEvent.change(baseline(), {target: {value: "a"}});
  expect(api).not.toHaveBeenCalled();
  expect(screen.queryByRole("button", {name: /Compare selected versions|Сравнить выбранные версии/})).toBeNull();
  fireEvent.change(candidate(), {target: {value: "a"}}); fireEvent.click(button());
  await screen.findByTestId("expert-revision-comparison-result");
  expect(api).toHaveBeenCalledWith("session", "run", "a", "a");
  expect(screen.getByText(/No mandatory bound changes|Обязательные границы не изменились/)).toBeInTheDocument();
  expect(screen.getByText(/No stored native parameter changes|Сохранённые обученные параметры не изменились/)).toBeInTheDocument();
});

it("ignores out-of-order responses and hides previous result during pair switch", async () => {
  let finish!: (value: Result) => void;
  const api = vi.spyOn(studioApi, "compareExpertRevisions")
    .mockImplementationOnce(() => new Promise(resolve => {finish = resolve;}))
    .mockResolvedValueOnce(result("a", "c"));
  render(<ExpertRevisionComparison {...context} />); open(); select("a", "b"); fireEvent.click(button());
  await waitFor(() => expect(api).toHaveBeenCalledTimes(1));
  expect(button()).toBeDisabled();
  fireEvent.change(candidate(), {target: {value: "c"}});
  expect(shown()).toBeNull(); fireEvent.click(button());
  const newResult = await screen.findByTestId("expert-revision-comparison-result");
  expect(newResult).toHaveTextContent(sha("c"));
  await act(async () => finish(result("a", "b")));
  expect(shown()).not.toHaveTextContent(sha("b"));
  expect(shown()).toHaveTextContent(sha("c"));
  fireEvent.change(baseline(), {target: {value: "b"}});
  expect(shown()).toBeNull();
});

it.each(["source", "revision", "model", "preprocessing", "structure", "schema"])(
  "rejects a response with mismatched %s", async mismatch => {
    const bad = result("a", "b");
    switch (mismatch) {
      case "source": bad.source_run_id = "other"; break;
      case "revision": bad.candidate.revision_id = "c"; break;
      case "model": bad.candidate.model_sha256 = sha("c"); break;
      case "preprocessing": bad.candidate.preprocessing_sha256 = sha("9"); break;
      case "structure": bad.candidate.structure_sha256 = sha("8"); break;
      case "schema": Object.assign(bad, {schema_version: 2}); break;
    }
    vi.spyOn(studioApi, "compareExpertRevisions").mockResolvedValue(bad);
    render(<ExpertRevisionComparison {...context} />); open(); select("a", "b"); fireEvent.click(button());
    expect(await screen.findByRole("alert")).toHaveTextContent(/binding mismatch|не соответствует выбранным версиям/);
    expect(shown()).toBeNull();
  });

it.each(["session", "runId"] as const)("clears selection and ignores response on %s switch", async field => {
  let finish!: (value: Result) => void;
  const api = vi.spyOn(studioApi, "compareExpertRevisions").mockImplementationOnce(() => new Promise(resolve => {finish = resolve;}));
  const view = render(<ExpertRevisionComparison {...context} />); open(); select("a", "b"); fireEvent.click(button());
  await waitFor(() => expect(api).toHaveBeenCalledTimes(1));
  view.rerender(<ExpertRevisionComparison {...{...context, [field]: "other"}} />); open();
  expect(baseline()).toHaveValue(""); expect(candidate()).toHaveValue("");
  await act(async () => finish(result("a", "b")));
  expect(shown()).toBeNull();
});

it("shows a missing/incompatible revision error, permits explicit retry, and drops missing history items", async () => {
  const api = vi.spyOn(studioApi, "compareExpertRevisions").mockRejectedValueOnce(new Error("404 missing revision"))
    .mockResolvedValueOnce(result("a", "b"));
  const view = render(<ExpertRevisionComparison {...context} />); open(); select("a", "b"); fireEvent.click(button());
  expect(await screen.findByRole("alert")).toHaveTextContent("404 missing revision");
  await waitFor(() => expect(button()).toBeEnabled()); fireEvent.click(button());
  await screen.findByTestId("expert-revision-comparison-result");
  expect(api).toHaveBeenCalledTimes(2);
  view.rerender(<ExpertRevisionComparison {...context} revisions={[revisions[0]]} />);
  expect(shown()).toBeNull(); expect(candidate()).toHaveValue("");
});

it("shows exact bound content, raw tensors including signed zero and membership metadata", async () => {
  const rule = {rule_id: "rule-1", feature: "x", operator: ">" as const, threshold: 0.7000000000000001, bound: "lower" as const, value: 1};
  const payload = result("a", "b");
  payload.mandatory_bounds.added = [{...rule, rule_id: "added-rule", value: 3}];
  payload.mandatory_bounds.removed = [{...rule, rule_id: "removed-rule", value: -1}];
  payload.mandatory_bounds.modified = [{rule_id: rule.rule_id, before: rule, after: {...rule, value: 2}}];
  payload.native_changes = [{address: "stages.0.blocks.0.block.variables.0.membership.centers", before: [-0], after: [0], metadata: {dtype: "torch.float32", shape: [1]}}];
  vi.spyOn(studioApi, "compareExpertRevisions").mockResolvedValue(payload);
  render(<ExpertRevisionComparison {...context} />); open(); select("a", "b"); fireEvent.click(button());
  const output = await screen.findByTestId("expert-revision-comparison-result");
  expect(output).toHaveTextContent("added-rule"); expect(output).toHaveTextContent("removed-rule");
  expect(output).toHaveTextContent("rule-1"); expect(output).toHaveTextContent("x > 0.7000000000000001 → y ≥ 2");
  expect(output).toHaveTextContent("membership.centers (torch.float32, [1])");
  expect(output).toHaveTextContent("[-0.0]"); expect(output).toHaveTextContent("[0]");
});


it("explains incompatible saved artifacts and never shows an unbound result", async () => {
  vi.spyOn(studioApi, "compareExpertRevisions").mockRejectedValue(new ProductApiError({
    code: "BROKEN_PROVENANCE", status: 422, detail: "Native model structures do not align"}));
  render(<ExpertRevisionComparison {...context} />); open(); select("a", "b"); fireEvent.click(button());
  expect(await screen.findByRole("alert")).toHaveTextContent(/incompatible|несовместимы/);
  expect(shown()).toBeNull();
});

it("discards an in-flight comparison on project close and reopen", async () => {
  let finish!: (value: Result) => void;
  const api = vi.spyOn(studioApi, "compareExpertRevisions")
    .mockImplementationOnce(() => new Promise(resolve => {finish = resolve;}))
    .mockResolvedValueOnce(result("b", "c"));
  const view = render(<ExpertRevisionComparison {...context} />); open(); select("a", "b"); fireEvent.click(button());
  await waitFor(() => expect(api).toHaveBeenCalledTimes(1));
  view.unmount();
  render(<ExpertRevisionComparison {...context} session="reopened" />); open(); select("b", "c"); fireEvent.click(button());
  await screen.findByTestId("expert-revision-comparison-result");
  await act(async () => finish(result("a", "b")));
  expect(shown()).toHaveTextContent(sha("c"));
  expect(shown()).not.toHaveTextContent(sha("a"));
  expect(api).toHaveBeenLastCalledWith("reopened", "run", "b", "c");
});
