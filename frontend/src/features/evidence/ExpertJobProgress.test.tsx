import "@testing-library/jest-dom/vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ProductJob, studioApi } from "../../api";
import { checkExpertJob, ExpertJobProgress, SavedExpertJob } from "./ExpertJobProgress";

vi.mock("../../components/StudioPrimitives", () => ({
  Button: (props: React.ButtonHTMLAttributes<HTMLButtonElement>) => <button {...props} />,
}));
const config = {learning_rate: .004, batch_size: 7, patience: 2};
function snapshot(status: ProductJob["status"], count: number, requested = 3): ProductJob {
  const best = count ? 1 : 0;
  return {schema_version: 2, kind: "expert_fine_tune", job_id: "a", status, progress: 1,
    request: {run_id: "run", revision_id: null, epochs: requested, config},
    output: status === "succeeded" ? {revision_id: "child"} : {},
    expert_training_progress: {requested_epochs: requested, completed_epochs: count,
      effective_config: config, best_epoch: best, history: Array.from({length: count}, (_, i) =>
        ({epoch: i + 1, train_loss: 1 / (i + 1), validation_loss: .5 + i, best_epoch: best})),
      summary: status === "succeeded" ? {...config, best_epoch: best, epochs_ran: count, validation_loss: .5} : null},
    created_at: "", started_at: null, finished_at: null, error: null, message: null, log: [],
    execution_backend_key: null, execution_backend_provider: null, execution_backend_version: null};
}
afterEach(() => {cleanup(); vi.restoreAllMocks();});

it("uses observed counts even at fraction one and waits for publication after the final epoch", () => {
  const view = render(<ExpertJobProgress job={snapshot("queued", 0)} />);
  expect(screen.getByText("0 / 3")).toBeVisible();
  expect(screen.queryByRole("list")).toBeNull();
  view.rerender(<ExpertJobProgress job={snapshot("running", 1)} />);
  expect(screen.getByText("1 / 3")).toBeVisible();
  expect(screen.getByRole("listitem")).toHaveTextContent("TRAIN 1 · VALIDATION 0.5");
  view.rerender(<ExpertJobProgress job={snapshot("running", 3)} />);
  expect(screen.getByRole("status")).toHaveTextContent(/Awaiting publication/);
  expect(screen.queryByText(/Published version/)).toBeNull();
});

it("shows an early published checkpoint separately from the last epoch loss", () => {
  render(<ExpertJobProgress job={snapshot("succeeded", 2)} />);
  expect(screen.getByText("2 / 3")).toBeVisible();
  expect(screen.getByText(/Early stopping/)).toBeVisible();
  expect(screen.getByText(/Saved checkpoint/)).toHaveTextContent("epoch 1 · VALIDATION 0.5");
  expect(screen.getAllByRole("listitem")[1]).toHaveTextContent("VALIDATION 1.5");
  expect(screen.getByRole("status")).toHaveTextContent("Published version child");
});

it.each(["failed", "cancelled"] as const)("keeps observed rows on %s without a published checkpoint", status => {
  render(<ExpertJobProgress job={snapshot(status, 2)} />);
  expect(screen.getByRole("status")).toHaveTextContent(status.toUpperCase());
  expect(screen.getAllByRole("listitem")).toHaveLength(2);
  expect(screen.queryByText(/Saved checkpoint|Published version/)).toBeNull();
});

it.each([null, undefined])("distinguishes legacy telemetry (%s) from observed zero", progress => {
  render(<ExpertJobProgress job={{...snapshot("running", 0), expert_training_progress: progress}} />);
  expect(screen.getByText(/history was not recorded/)).toBeVisible();
  expect(screen.queryByText(/0 \/ 3/)).toBeNull();
});

it("rejects inconsistent records and a receipt for another frozen request", () => {
  const job = snapshot("running", 2);
  const p = job.expert_training_progress!;
  const valid = () => checkExpertJob(job, "a", "run", {revision: null, epochs: 3, config});
  expect(valid).not.toThrow();
  expect(() => checkExpertJob(job, "b", "run")).toThrow();
  expect(() => checkExpertJob(job, "a", "other")).toThrow();
  expect(() => checkExpertJob(job, "a", "run", {revision: "different", epochs: 3, config})).toThrow();
  for (const bad of [{completed_epochs: 0}, {requested_epochs: 4}, {best_epoch: 2},
    {effective_config: {...config, patience: null}}, {history: [p.history[0], {...p.history[1], train_loss: NaN}]},
    {history: [p.history[1], p.history[0]]}]) {
    expect(() => checkExpertJob({...job, expert_training_progress: {...p, ...bad}}, "a", "run")).toThrow();
  }
});

it("reads a saved job without a start call, suppresses stale lookup and reports invalid data", async () => {
  const start = vi.spyOn(studioApi, "startExpertJob");
  let finish!: (j: ProductJob) => void;
  const get = vi.spyOn(studioApi, "expertJob").mockImplementationOnce(() => new Promise(r => {finish = r;}))
    .mockResolvedValueOnce(snapshot("running", 2));
  render(<SavedExpertJob session="reopen" run="run" suggestedId="a" />);
  fireEvent.click(screen.getByText("Saved job history"));
  const inspect = screen.getByRole("button", {name: "Show saved progress"});
  fireEvent.click(inspect);
  expect(get).toHaveBeenCalledWith("reopen", "run", "a");
  fireEvent.change(screen.getByRole("textbox"), {target: {value: "b"}});
  await act(async () => finish(snapshot("succeeded", 3)));
  expect(screen.queryByTestId("expert-job-progress")).toBeNull();
  fireEvent.click(inspect);
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Invalid fine-tuning receipt"));
  expect(screen.queryByTestId("expert-job-progress")).toBeNull();
  expect(start).not.toHaveBeenCalled();
});
