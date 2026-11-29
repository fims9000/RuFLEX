import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { ButtonHTMLAttributes } from "react";
import { studioApi } from "../../api";
import { StrictExpertRules } from "./StrictExpertRules";

vi.mock("../../components/StudioPrimitives", () => ({
  Button: ({view: _view, ...props}: ButtonHTMLAttributes<HTMLButtonElement> & {view?: string}) => <button {...props} />,
}));
type StartArgs = Parameters<typeof studioApi.startExpertJob>;
function receipt([, run, revision, epochs, id, config]: StartArgs, child?: string) {
  return {job_id: id, kind: "expert_fine_tune", status: child ? "succeeded" : "queued",
    request: {run_id: run, revision_id: revision, epochs, config}, output: child ? {revision_id: child} : {}};
}
const project = {project_id: "p", session_id: "s", read_only: false};
const modelHash = "a".repeat(64), preprocessingHash = "b".repeat(64);
const run = {run_id: "r", feature_columns: ["x"], model_artifact_sha256: modelHash, preprocessing_artifact_sha256: preprocessingHash, learning_rate: .01, batch_size: 32, patience: 8};
const revision = {schema_version: 1 as const, source_run_id: "r", source_model_sha256: modelHash,
  preprocessing_sha256: preprocessingHash, split_identity: "split", revision_id: "v", parent_revision_id: null, model_sha256: modelHash, rules: [
  {rule_id: "rule", feature: "x", operator: ">" as const, threshold: .7, bound: "lower" as const, value: 1}], fine_tuning_epochs: null};
beforeEach(() => {
  sessionStorage.clear();
  vi.spyOn(studioApi, "expertHistory").mockResolvedValue({revisions: [revision], predictions: []});
  vi.spyOn(studioApi, "expertBatches").mockResolvedValue([]);
  vi.spyOn(studioApi, "nativeExpertRulesSnapshot").mockImplementation(async (_session, _run, revision) => {
    const rules = {schema_version: 1, source_run_id: "r", revision_id: revision, layers: [], editable: false as const,
      model_sha256: modelHash, preprocessing_sha256: preprocessingHash, rules_sha256: "c".repeat(64), feature_columns: ["x"], scope: "native"};
    return {rules, json: JSON.stringify(rules)};
  });
  vi.spyOn(studioApi, "nativeExpertChanges").mockImplementation(async (_session, run, revision) => ({source_run_id: run, revision_id: revision, parent_revision_id: null, parent_model_sha256: modelHash, model_sha256: modelHash, changes: []}));
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); });

async function setup() {
  const rendered = render(<StrictExpertRules project={project as never} run={run as never} />);
  await waitFor(() => expect(screen.getByRole("combobox", {name: /Model revision|Версия модели/})).toBeEnabled());
  fireEvent.change(screen.getByRole("combobox", {name: /Model revision|Версия модели/}), {target: {value: "v"}});
  return rendered;
}

it("serializes two synchronous form submissions and preserves a newer draft", async () => {
  let resolve!: (value: typeof revision) => void;
  const save = vi.spyOn(studioApi, "saveExpertRules").mockImplementation(() => new Promise(r => { resolve = r; }));
  const {container} = await setup();
  const form = container.querySelector("form")!;
  act(() => { fireEvent.submit(form); fireEvent.submit(form); });
  expect(save).toHaveBeenCalledTimes(1);
  // Programmatic changes model a delayed edit delivered while the request runs.
  fireEvent.change(screen.getByLabelText(/Bound value|Значение границы/), {target: {value: "2"}});
  await act(async () => resolve({...revision, revision_id: "saved"}));
  expect(screen.getByLabelText(/Bound value|Значение границы/)).toHaveValue(2);
  expect(screen.getByRole("combobox", {name: /Model revision|Версия модели/})).toHaveValue("v");
});

it("recovers a lost response with the exact same request ID after remount", async () => {
  const save = vi.spyOn(studioApi, "saveExpertRules").mockRejectedValueOnce(new Error("connection lost"))
    .mockResolvedValue({...revision, revision_id: "saved"});
  const rendered = await setup();
  fireEvent.submit(rendered.container.querySelector("form")!);
  await screen.findByRole("button", {name: /Recover exact request|Восстановить тот же запрос/});
  const id = save.mock.calls[0][4];
  rendered.unmount();
  render(<StrictExpertRules project={{...project, session_id: "reopened"} as never} run={run as never} />);
  const recover = await screen.findByRole("button", {name: /Recover exact request|Восстановить тот же запрос/});
  await waitFor(() => expect(recover).toBeEnabled());
  fireEvent.click(recover);
  await waitFor(() => expect(save).toHaveBeenCalledTimes(2));
  expect(save.mock.calls[1][4]).toBe(id);
  expect(save.mock.calls[1][0]).toBe("reopened");
  await waitFor(() => expect(sessionStorage.length).toBe(0));
});

it("does not overwrite newer CSV text with a delayed file read", async () => {
  await setup();
  let finish!: (value: string) => void;
  const file = new File(["x\n0.9\n"], "inputs.csv", {type: "text/csv"});
  Object.defineProperty(file, "text", {value: () => new Promise<string>(resolve => {finish = resolve;})});
  fireEvent.change(screen.getByLabelText(/CSV file|Файл CSV/), {target: {files: [file]}});
  const input = screen.getByLabelText(/CSV inputs|Входы CSV/);
  fireEvent.change(input, {target: {value: "x\n0.8\n"}});
  await act(async () => finish("x\n0.9\n"));
  expect(input).toHaveValue("x\n0.8\n");
});

it("serializes cancellation and resume before React updates", async () => {
  const job = receipt(["s", "r", "v", 1, "job"]);
  sessionStorage.setItem("ruflex.expert.job:p:r", "job");
  vi.spyOn(studioApi, "expertJob").mockResolvedValue(job as never);
  let finish!: (value: unknown) => void;
  const control = vi.spyOn(studioApi, "controlExpertJob").mockImplementation(() => new Promise(resolve => {finish = resolve as never;}));
  render(<StrictExpertRules project={project as never} run={run as never} />);
  const cancel = await screen.findByRole("button", {name: /Request cancellation|Запросить отмену/});
  const resume = screen.getByRole("button", {name: /Resume saved job|Продолжить сохранённую задачу/});
  act(() => {fireEvent.click(cancel); fireEvent.click(cancel); fireEvent.click(resume);});
  expect(control).toHaveBeenCalledTimes(1);
  expect(control.mock.calls[0][3]).toBe("cancel");
  await act(async () => finish({...job, status: "cancelled"}));
});

it("allows native JSON export in read-only mode but disables expert writes", async () => {
  render(<StrictExpertRules project={{...project, read_only: true} as never} run={run as never} />);
  await waitFor(() => expect(document.querySelector('[data-ruflex-action="expert_rules.native_rules_export"]')).toBeInTheDocument());
  expect(document.querySelector('[data-ruflex-action="expert_rules.native_rules_export"]')).not.toBeDisabled();
  expect(document.querySelector('[data-ruflex-action="expert_rules.save"]')).toBeDisabled();
});

const control = (suffix: string) => document.querySelector(`[data-ruflex-action=${JSON.stringify("expert_rules.fine_tune" + suffix)}]`) as HTMLInputElement;
const config = {learning_rate: .004, batch_size: 7, patience: null};
const completedRevision = {...revision, revision_id: 'tuned', parent_revision_id: 'v', fine_tuning_epochs: 2,
  fine_tuning_config: config, fine_tuning_summary: {...config, epochs_ran: 2, best_epoch: 1, validation_loss: .1}};

it('uses inherited settings, validates explicit edits, and submits one exact config', async () => {
  const start = vi.spyOn(studioApi, 'startExpertJob').mockImplementation(async (...args) => receipt(args) as never);
  vi.spyOn(studioApi, 'expertJob').mockImplementation(async () => receipt(start.mock.calls[0]) as never);
  await setup();
  expect(control('_learning_rate')).toHaveValue(.01);
  expect(control('_batch_size')).toHaveValue(32);
  expect(control('_patience')).toHaveValue(8);
  fireEvent.change(control('_learning_rate'), {target: {value: '0'}});
  expect(control('')).toBeDisabled();
  fireEvent.click(control('_reset'));
  expect(control('_learning_rate')).toHaveValue(.01);
  fireEvent.change(control('_epochs'), {target: {value: '2'}});
  fireEvent.change(control('_learning_rate'), {target: {value: '.004'}});
  fireEvent.change(control('_batch_size'), {target: {value: '7'}});
  fireEvent.change(control('_patience'), {target: {value: ''}});
  const form = screen.getByTestId('expert-fine-tune-settings');
  act(() => {fireEvent.submit(form); fireEvent.submit(form);});
  expect(start).toHaveBeenCalledTimes(1);
  expect(start).toHaveBeenCalledWith('s', 'r', 'v', 2, expect.any(String), config);
});

it('replays the full persisted config and UUID after a lost job response and reopening', async () => {
  const start = vi.spyOn(studioApi, 'startExpertJob').mockRejectedValueOnce(new Error('connection lost'))
    .mockImplementation(async (...args) => receipt(args) as never);
  vi.spyOn(studioApi, 'expertJob').mockImplementation(async () => receipt(start.mock.calls[0]) as never);
  const rendered = await setup();
  fireEvent.change(control('_epochs'), {target: {value: '2'}});
  fireEvent.change(control('_learning_rate'), {target: {value: '.004'}});
  fireEvent.change(control('_batch_size'), {target: {value: '7'}});
  fireEvent.change(control('_patience'), {target: {value: ''}});
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  await screen.findByRole('button', {name: /Recover exact request|Восстановить тот же запрос/});
  const persisted = JSON.parse(sessionStorage.getItem('ruflex.expert.pending:p:r')!);
  expect(persisted.config).toEqual(config);
  expect(persisted.epochs).toBe(2);
  const call = start.mock.calls[0];
  rendered.unmount();
  render(<StrictExpertRules project={{...project, session_id: 'reopened'} as never} run={run as never} />);
  const recover = await screen.findByRole('button', {name: /Recover exact request|Восстановить тот же запрос/});
  await waitFor(() => expect(recover).toBeEnabled());
  fireEvent.click(recover);
  await waitFor(() => expect(start).toHaveBeenCalledTimes(2));
  expect(start.mock.calls[1]).toEqual(['reopened', ...call.slice(1)]);
});

it('inherits exact prior settings through a bounds-only descendant and resets when switching', async () => {
  vi.mocked(studioApi.expertHistory).mockResolvedValue({revisions: [revision, completedRevision,
    {...revision, revision_id: 'edit', parent_revision_id: 'tuned'}], predictions: []});
  await setup();
  const select = screen.getByRole('combobox', {name: /Model revision|Версия модели/});
  fireEvent.change(select, {target: {value: 'edit'}});
  expect(control('_epochs')).toHaveValue(2);
  expect(control('_learning_rate')).toHaveValue(.004);
  expect(control('_batch_size')).toHaveValue(7);
  expect(control('_patience')).toHaveValue(null);
  fireEvent.change(control('_learning_rate'), {target: {value: '.009'}});
  fireEvent.change(select, {target: {value: 'v'}});
  expect(control('_learning_rate')).toHaveValue(.01);
  expect(control('_epochs')).toHaveValue(1);
});

it('does not replace newer settings on a delayed job response or after source switch', async () => {
  let resolve!: (value: unknown) => void;
  const start = vi.spyOn(studioApi, 'startExpertJob').mockImplementation(() => new Promise(r => {resolve = r as never;}));
  vi.spyOn(studioApi, 'expertJob').mockImplementation(async () => receipt(start.mock.calls[0], 'tuned') as never);
  const rendered = await setup();
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  expect(start).toHaveBeenCalledTimes(1);
  fireEvent.change(control('_learning_rate'), {target: {value: '.009'}});
  vi.mocked(studioApi.expertHistory).mockResolvedValue({revisions: [revision, completedRevision], predictions: []});
  await act(async () => resolve(receipt(start.mock.calls[0], 'tuned')));
  await waitFor(() => expect(studioApi.expertHistory).toHaveBeenCalledTimes(2));
  expect(screen.getByRole('combobox', {name: /Model revision|Версия модели/})).toHaveValue('v');
  expect(control('_learning_rate')).toHaveValue(.009);
  let second!: (value: unknown) => void;
  start.mockImplementationOnce(() => new Promise(r => {second = r as never;}));
  await waitFor(() => expect(control('')).toBeEnabled());
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  rendered.rerender(<StrictExpertRules project={{...project, session_id: 's2'} as never} run={{...run, run_id: 'r2'} as never} />);
  await act(async () => second({job_id: 'old-job', status: 'succeeded', output: {revision_id: 'tuned'}}));
  expect(screen.getByRole('combobox', {name: /Model revision|Версия модели/})).toHaveValue('');
  expect(control('_learning_rate')).toHaveValue(.01);
});

const rootChild = {...completedRevision, schema_version: 2 as const, source_run_id: 'r',
  revision_id: 'root-child', parent_revision_id: null, rules: []};
const rootSelector = () => screen.getByRole('combobox', {name: /Model revision|Версия модели/});
async function rootSetup(revisions: typeof rootChild[] = []) {
  vi.mocked(studioApi.expertHistory).mockResolvedValue({revisions, predictions: []});
  const rendered = render(<StrictExpertRules project={project as never} run={run as never} />);
  await waitFor(() => expect(rootSelector()).toHaveValue(''));
  return rendered;
}

it('continues the original in empty history with actual null and original defaults, once', async () => {
  const start = vi.spyOn(studioApi, 'startExpertJob').mockImplementation(async (...args) => receipt(args) as never);
  vi.spyOn(studioApi, 'expertJob').mockImplementation(async (_s, _r, id) => {
    vi.mocked(studioApi.expertHistory).mockResolvedValue({revisions: [rootChild], predictions: []});
    return receipt(start.mock.calls[0], rootChild.revision_id) as never;
  });
  await rootSetup();
  expect(control('')).toBeEnabled();
  expect(document.querySelector('[data-ruflex-action="expert_rules.save"]')).toBeDisabled();
  const form = screen.getByTestId('expert-fine-tune-settings');
  act(() => {fireEvent.submit(form); fireEvent.submit(form);});
  expect(start).toHaveBeenCalledTimes(1);
  expect(start).toHaveBeenCalledWith('s', 'r', null, 1, expect.any(String), {learning_rate: .01, batch_size: 32, patience: 8});
  await waitFor(() => expect(rootSelector()).toHaveValue(rootChild.revision_id));
  expect(rootSelector().querySelector('option:checked')).toHaveTextContent(/Fine-tuning without mandatory bounds|Дообучение без обязательных границ/);
  expect(screen.queryByLabelText(/Bound value|Значение границы/)).toBeNull();
});

it('replays root null and overrides on reopening without selecting a recovered child over a new draft', async () => {
  const start = vi.spyOn(studioApi, 'startExpertJob').mockRejectedValueOnce(new Error('lost'))
    .mockImplementation(async (...args) => receipt(args, rootChild.revision_id) as never);
  vi.spyOn(studioApi, 'expertJob').mockImplementation(async () => receipt(start.mock.calls[0], rootChild.revision_id) as never);
  const first = await rootSetup();
  fireEvent.change(control('_epochs'), {target: {value: '2'}});
  fireEvent.change(control('_learning_rate'), {target: {value: '.004'}});
  fireEvent.change(control('_batch_size'), {target: {value: '7'}});
  fireEvent.change(control('_patience'), {target: {value: ''}});
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  await screen.findByRole('button', {name: /Recover exact request|Восстановить тот же запрос/});
  const original = start.mock.calls[0];
  expect(original.slice(2)).toEqual([null, 2, expect.any(String), config]);
  const persisted = JSON.parse(sessionStorage.getItem('ruflex.expert.pending:p:r')!);
  expect(persisted.revision).toBeNull();
  expect(persisted.config).toEqual(config);
  first.unmount();
  vi.mocked(studioApi.expertHistory).mockResolvedValue({revisions: [rootChild], predictions: []});
  render(<StrictExpertRules project={{...project, session_id: 'reopened'} as never} run={run as never} />);
  const recover = await screen.findByRole('button', {name: /Recover exact request|Восстановить тот же запрос/});
  await waitFor(() => expect(recover).toBeEnabled());
  fireEvent.change(control('_learning_rate'), {target: {value: '.009'}});
  fireEvent.click(recover);
  await waitFor(() => expect(start).toHaveBeenCalledTimes(2));
  expect(start.mock.calls[1]).toEqual(['reopened', ...original.slice(1)]);
  await waitFor(() => expect(control('')).toBeEnabled());
  expect(rootSelector()).toHaveValue('');
  expect(control('_learning_rate')).toHaveValue(.009);
  expect(rootSelector().querySelectorAll('option')).toHaveLength(2);
});

it('continues an older exact saved UUID without changing the comparison pair or dirty bounds', async () => {
  const sibling = {...rootChild, revision_id: 'newer'};
  const child = {...rootChild, revision_id: 'grandchild', parent_revision_id: rootChild.revision_id};
  let finish!: (value: unknown) => void;
  const start = vi.spyOn(studioApi, 'startExpertJob').mockImplementation(() => new Promise(resolve => {finish = resolve as never;}));
  vi.spyOn(studioApi, 'expertJob').mockImplementation(async () => receipt(start.mock.calls[0], child.revision_id) as never);
  await rootSetup([sibling, rootChild]);
  fireEvent.change(rootSelector(), {target: {value: rootChild.revision_id}});
  fireEvent.click(screen.getByText(/Compare two saved expert versions|Сравнить две сохранённые экспертные версии/));
  const baseline = screen.getByLabelText(/Baseline version|Базовая версия/);
  const candidate = screen.getByLabelText(/Candidate version|Сравниваемая версия/);
  fireEvent.change(baseline, {target: {value: rootChild.revision_id}});
  fireEvent.change(candidate, {target: {value: sibling.revision_id}});
  fireEvent.click(screen.getByRole('button', {name: /Add mandatory rule|Добавить обязательное правило/}));
  fireEvent.change(screen.getByLabelText(/Bound value|Значение границы/), {target: {value: '3'}});
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  expect(start).toHaveBeenCalledWith('s', 'r', rootChild.revision_id, 2, expect.any(String), config);
  fireEvent.change(screen.getByLabelText(/Bound value|Значение границы/), {target: {value: '4'}});
  vi.mocked(studioApi.expertHistory).mockResolvedValue({revisions: [child, sibling, rootChild], predictions: []});
  await act(async () => finish(receipt(start.mock.calls[0], child.revision_id)));
  await waitFor(() => expect(control('')).toBeEnabled());
  expect(rootSelector()).toHaveValue(rootChild.revision_id);
  expect(baseline).toHaveValue(rootChild.revision_id);
  expect(candidate).toHaveValue(sibling.revision_id);
  expect(screen.getByLabelText(/Bound value|Значение границы/)).toHaveValue(4);
});

it('does not turn a missing open receipt selection into root', async () => {
  sessionStorage.setItem('ruflex.expert.open:p:r', JSON.stringify({revision_id: 'missing', batch_id: null}));
  const start = vi.spyOn(studioApi, 'startExpertJob');
  render(<StrictExpertRules project={project as never} run={run as never} />);
  await waitFor(() => expect(rootSelector()).toBeEnabled());
  expect(rootSelector()).toHaveValue('__missing__');
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  expect(start).not.toHaveBeenCalled();
  fireEvent.change(rootSelector(), {target: {value: ''}});
  expect(control('')).toBeEnabled();
});

it('keeps a pending root request on close and ignores a late response from the old session', async () => {
  let finish!: (value: unknown) => void;
  const start = vi.spyOn(studioApi, 'startExpertJob').mockImplementation(() => new Promise(resolve => {finish = resolve as never;}));
  const view = await rootSetup();
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  expect(start).toHaveBeenCalledTimes(1);
  const raw = sessionStorage.getItem('ruflex.expert.pending:p:r');
  expect(raw).not.toBeNull();
  view.rerender(<StrictExpertRules project={{...project, project_id: 'other', session_id: 's2'} as never} run={run as never} />);
  await waitFor(() => expect(rootSelector()).toHaveValue(''));
  const events = vi.fn();
  window.addEventListener('ruflex:expert-evidence-updated', events);
  try {
    await act(async () => finish({job_id: 'old-job', status: 'succeeded', output: {revision_id: rootChild.revision_id}}));
    expect(events).not.toHaveBeenCalled();
    expect(sessionStorage.getItem('ruflex.expert.pending:p:r')).toBe(raw);
    expect(rootSelector().querySelectorAll('option')).toHaveLength(1);
    expect(control('')).toBeEnabled();
  } finally { window.removeEventListener('ruflex:expert-evidence-updated', events); }
});

it('read-only empty-bound versions allow exact unsaved inference but reject training and saved forecast', async () => {
  vi.mocked(studioApi.expertHistory).mockResolvedValue({revisions: [rootChild], predictions: []});
  const start = vi.spyOn(studioApi, 'startExpertJob');
  const savePrediction = vi.spyOn(studioApi, 'predictWithExpertRules');
  const infer = vi.spyOn(studioApi, 'inferExpertModel').mockResolvedValue({source_run_id: 'r', revision_id: rootChild.revision_id,
    model_sha256: modelHash, inputs: {x: .8}, base_prediction: .3, final_prediction: .3, matched_rule_ids: []});
  render(<StrictExpertRules project={{...project, read_only: true} as never} run={run as never} />);
  await waitFor(() => expect(rootSelector()).toBeEnabled());
  fireEvent.change(rootSelector(), {target: {value: rootChild.revision_id}});
  expect(control('')).toBeDisabled();
  fireEvent.submit(screen.getByTestId('expert-fine-tune-settings'));
  expect(start).not.toHaveBeenCalled();
  fireEvent.change(screen.getByLabelText('x', {exact: true}), {target: {value: '.8'}});
  fireEvent.click(screen.getByRole('button', {name: /Calculate without saving|Рассчитать без сохранения/}));
  expect(infer).toHaveBeenCalledWith('s', 'r', {x: .8}, rootChild.revision_id);
  expect(await screen.findByTestId('expert-inference-result')).toHaveTextContent(rootChild.revision_id);
  expect(savePrediction).not.toHaveBeenCalled();
  expect(document.querySelector('[data-ruflex-action="expert_rules.package_export"]')).toBeEnabled();
});

it('serializes explicit null in both API transports, rather than omitting revision_id', async () => {
  const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('{}', {status: 201, headers: {'Content-Type': 'application/json'}}));
  await studioApi.startExpertJob('s', 'r', null, 1, 'request-id', config);
  fetchMock.mockResolvedValueOnce(new Response('{}', {status: 201, headers: {'Content-Type': 'application/json'}}));
  await studioApi.fineTuneExpertModel('s', 'r', null, 1, 'request-id', config);
  for (const [, init] of fetchMock.mock.calls) {
    expect(JSON.parse(String(init?.body))).toEqual({revision_id: null, epochs: 1, request_id: 'request-id', config});
  }
  expect(fetchMock).toHaveBeenCalledTimes(2);
});
