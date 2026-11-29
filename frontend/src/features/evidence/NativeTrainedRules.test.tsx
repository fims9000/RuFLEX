import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { ButtonHTMLAttributes } from "react";
import { NativeRules, studioApi } from "../../api";
import { NativeTrainedRules } from "./NativeTrainedRules";
import { downloadExpertBlob } from "./ExpertBatchResult";
import { nativeRulesDownload, nativeRulesFilename, formatNativeParameter } from "./nativeRulesSnapshot";

vi.mock("../../components/StudioPrimitives", () => ({
  Button: (props: ButtonHTMLAttributes<HTMLButtonElement>) => <button {...props} />,
}));
vi.mock("./ExpertBatchResult", () => ({downloadExpertBlob: vi.fn()}));
const modelA = 'a'.repeat(64), modelB = 'b'.repeat(64), parentA = 'c'.repeat(64), parentB = 'd'.repeat(64);
const preprocessing = 'e'.repeat(64), rulesHash = 'f'.repeat(64);
const modelFor = (revision: string | null) => revision === 'b' ? modelB : modelA;
const parentFor = (revision: string | null) => revision === 'b' ? parentB : parentA;
function selection(revision: string | null = 'a') {
  return {session: 'session', runId: 'run', revision, modelSha: modelFor(revision),
    preprocessingSha: preprocessing, parentRevision: null, parentModelSha: parentFor(revision)};
}
function result(revision: string | null, model = modelFor(revision), extra: Partial<NativeRules> = {}) {
  const rules: NativeRules = {schema_version: 1, source_run_id: 'run', revision_id: revision,
    model_sha256: model, preprocessing_sha256: preprocessing, rules_sha256: rulesHash,
    editable: false, feature_columns: ['x'], scope: 'normalized/hidden', layers: [], ...extra};
  return {rules, json: JSON.stringify(rules)};
}
const exportButton = () => document.querySelector<HTMLButtonElement>('[data-ruflex-action="expert_rules.native_rules_export"]');
function blobText(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = reject;
    reader.readAsText(blob);
  });
}

afterEach(() => {cleanup(); vi.restoreAllMocks(); vi.mocked(downloadExpertBlob).mockClear();});
beforeEach(() => {
  vi.spyOn(studioApi, 'nativeExpertChanges').mockImplementation(async (_session, run, revision) => ({
    source_run_id: run, revision_id: revision, parent_revision_id: null,
    parent_model_sha256: parentFor(revision), model_sha256: modelFor(revision), changes: [],
  }));
});

it("ignores an older response after selecting a different model version", async () => {
  let finish!: (value: ReturnType<typeof result>) => void;
  vi.spyOn(studioApi, 'nativeExpertRulesSnapshot').mockImplementationOnce(() => new Promise(resolve => {finish = resolve;}))
    .mockResolvedValueOnce(result('b'));
  const view = render(<NativeTrainedRules {...selection('a')} />);
  view.rerender(<NativeTrainedRules {...selection('b')} />);
  await waitFor(() => expect(screen.getByText(new RegExp(modelB))).toBeInTheDocument());
  await act(async () => finish(result('a')));
  expect(screen.queryByText(new RegExp(modelA))).not.toBeInTheDocument();
  fireEvent.click(exportButton()!);
  const [blob, name] = vi.mocked(downloadExpertBlob).mock.calls[0];
  expect(name).toBe('native-rules-run-b.json');
  expect(JSON.parse(await blobText(blob)).revision_id).toBe('b');
});

it("rejects rules bound to a different selected version", async () => {
  vi.spyOn(studioApi, 'nativeExpertRulesSnapshot').mockResolvedValue(result('wrong', modelB));
  render(<NativeTrainedRules {...selection('a')} />);
  const alert = await screen.findByRole('alert');
  expect(alert).toHaveTextContent(/does not match|не соответствуют/);
  expect(screen.queryByText(new RegExp(modelB))).not.toBeInTheDocument();
  expect(exportButton()).toBeNull();
});

it("ignores a parameter comparison from an older selection", async () => {
  type Comparison = Awaited<ReturnType<typeof studioApi.nativeExpertChanges>>;
  let finish!: (value: Comparison) => void;
  const comparison = (revision: string): Comparison => ({source_run_id: 'run', revision_id: revision,
    parent_revision_id: null, parent_model_sha256: parentFor(revision), model_sha256: modelFor(revision), changes: []});
  vi.mocked(studioApi.nativeExpertChanges).mockImplementationOnce(() => new Promise(resolve => {finish = resolve;}))
    .mockResolvedValueOnce(comparison('b'));
  vi.spyOn(studioApi, 'nativeExpertRulesSnapshot').mockImplementation(async (_s, _r, revision) => result(revision));
  const view = render(<NativeTrainedRules {...selection('a')} />);
  view.rerender(<NativeTrainedRules {...selection('b')} />);
  await screen.findByText(new RegExp(parentB));
  await act(async () => finish(comparison('a')));
  expect(screen.queryByText(new RegExp(parentA))).not.toBeInTheDocument();
  expect(screen.getByText(/No stored parameter changes|Сохранённые параметры модели не изменились/)).toBeInTheDocument();
});

it.each([
  {source_run_id: 'wrong'}, {model_sha256: modelB}, {parent_revision_id: 'wrong'}, {parent_model_sha256: parentB},
])("rejects a comparison with mismatched identity: %j", async extra => {
  vi.mocked(studioApi.nativeExpertChanges).mockResolvedValue({source_run_id: 'run', revision_id: 'a',
    parent_revision_id: null, parent_model_sha256: parentA, model_sha256: modelA, changes: [], ...extra});
  vi.spyOn(studioApi, 'nativeExpertRulesSnapshot').mockResolvedValue(result('a'));
  render(<NativeTrainedRules {...selection('a')} />);
  expect(await screen.findByRole('alert')).toHaveTextContent(/Comparison does not match|Сравнение не соответствует/);
  expect(screen.queryByTestId('native-parameter-changes')).not.toBeInTheDocument();
});

it.each([
  {source_run_id: 'other'}, {model_sha256: modelB}, {preprocessing_sha256: modelB}, {rules_sha256: 'broken'},
])("does not offer export for an invalid snapshot binding: %j", async extra => {
  vi.spyOn(studioApi, 'nativeExpertRulesSnapshot').mockResolvedValue(result('a', modelA, extra));
  render(<NativeTrainedRules {...selection('a')} />);
  expect(await screen.findByRole('alert')).toHaveTextContent(/does not match|не соответствуют/);
  expect(exportButton()).toBeNull();
  expect(downloadExpertBlob).not.toHaveBeenCalled();
});

it("removes a previously loaded export on selection change, including a missing revision", async () => {
  let reject!: (error: Error) => void;
  const api = vi.spyOn(studioApi, 'nativeExpertRulesSnapshot').mockResolvedValueOnce(result('a'))
    .mockImplementationOnce(() => new Promise((_resolve, failure) => {reject = failure;}));
  const view = render(<NativeTrainedRules {...selection('a')} />);
  await waitFor(() => expect(exportButton()).toBeInTheDocument());
  view.rerender(<NativeTrainedRules {...selection('b')} />);
  expect(exportButton()).toBeNull();
  await act(async () => reject(new Error('404: missing revision')));
  expect(await screen.findByRole('alert')).toHaveTextContent('404: missing revision');
  expect(exportButton()).toBeNull();
  expect(api).toHaveBeenCalledTimes(2);
  expect(downloadExpertBlob).not.toHaveBeenCalled();
});

it("downloads the original JSON text with exact numeric representation and no second request", async () => {
  const base = result(null);
  const raw = base.json.replace('"layers":[]', '"layers":[{"address":"decision_layer","kind":"decision","block_name":"flat_decision","stage_name":null,"variables":[],"rules":[{"rule_id":"id","rule_index":0,"rule_name":"r","antecedent":"a","consequent":"c","gate_probability":0.5,"parameters":{"weights":[-0.0,1.0,0.10000000149011612]},"parameter_metadata":{"weights":{"dtype":"torch.float32","shape":[3]}}}]}]');
  const api = vi.spyOn(studioApi, 'nativeExpertRulesSnapshot').mockResolvedValue({rules: JSON.parse(raw), json: raw});
  render(<NativeTrainedRules {...selection(null)} />);
  await waitFor(() => expect(exportButton()).toBeInTheDocument());
  fireEvent.click(exportButton()!);
  const [blob, filename] = vi.mocked(downloadExpertBlob).mock.calls[0];
  expect(filename).toBe('native-rules-run-original.json');
  expect(await blobText(blob)).toBe(raw);
  expect(screen.getByText('[-0.0,1,0.10000000149011612]')).toBeInTheDocument();
  expect(api).toHaveBeenCalledTimes(1);
});

it("does not serialize a stale or malformed snapshot and sanitizes download filenames", () => {
  expect(() => nativeRulesDownload(result('a').json, selection('b'))).toThrow(/binding mismatch/);
  expect(() => nativeRulesDownload('{', selection('a'))).toThrow();
  expect(nativeRulesFilename('../run:unsafe', 'a\\b')).toBe('native-rules-___run_unsafe-a_b.json');
  expect(formatNativeParameter([-0, 0, [1.25]])).toBe('[-0.0,0,[1.25]]');
});

it("discards a pending snapshot on project close and supports the new read-only session", async () => {
  let finish!: (value: ReturnType<typeof result>) => void;
  vi.spyOn(studioApi, 'nativeExpertRulesSnapshot')
    .mockImplementationOnce(() => new Promise(resolve => {finish = resolve;}))
    .mockResolvedValueOnce(result('b'));
  const view = render(<NativeTrainedRules {...selection('a')} />);
  view.unmount();
  render(<NativeTrainedRules {...selection('b')} session="read-only-reopened" />);
  await waitFor(() => expect(exportButton()).toBeInTheDocument());
  await act(async () => finish(result('a')));
  fireEvent.click(exportButton()!);
  const [blob] = vi.mocked(downloadExpertBlob).mock.calls[0];
  expect(JSON.parse(await blobText(blob)).revision_id).toBe('b');
  expect(screen.queryByText(new RegExp(modelA))).not.toBeInTheDocument();
});
