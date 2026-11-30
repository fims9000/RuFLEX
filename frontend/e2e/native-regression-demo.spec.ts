import { expect, test, type APIResponse } from "@playwright/test";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import type { ExpertBatch, ExpertHistory, ProductJob, TrainingRun } from "../src/api";

const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const label = (en: string, russian: string) => ru ? russian : en;
const sha = (data: Buffer | string) => createHash("sha256").update(data).digest("hex");

test("build and reopen the synthetic native regression demonstration", async ({page}, info) => {
  test.setTimeout(150_000);
  const output = process.env.RUFLEX_REGRESSION_DEMO_OUTPUT
    ? resolve(process.env.RUFLEX_REGRESSION_DEMO_OUTPUT) : info.outputPath("native-regression");
  mkdirSync(dirname(output), {recursive: true});
  mkdirSync(output); // Exclusive leaf creation, including when two builders race.
  const path = join(output, "project");
  const save = (name: string, value: unknown) =>
    writeFileSync(join(output, name), JSON.stringify(value, null, 2) + "\n", {flag: "wx"});
  const api = "http://127.0.0.1:8010/api/projects";
  async function checked(reply: APIResponse) {
    expect(reply.ok(), await reply.text()).toBeTruthy();
    return reply.status() === 204 ? undefined : reply.json();
  }
  const post = async (suffix: string, data: object) => checked(await page.request.post(api + suffix, {data}));
  const get = async (suffix: string) => checked(await page.request.get(api + suffix));
  const csv = "speed,load,target\n" + Array.from({length: 80}, (_, i) => {
    const speed = (i % 10) + 1, load = Math.floor(i / 10) + 1;
    return [speed, load, (2 * speed + 3 * load + speed * load) / 10].join(",");
  }).join("\n") + "\n";
  writeFileSync(join(output, "regression.csv"), csv, {flag: "wx"});
  const created = await post("", {path, name: "Синтетическая регрессия · продолжение обучения"});
  const session_id = created.session_id;
  await post("/dataset/confirm", {session_id, csv_text: csv, target: "target", task: "regression"});
  const run: TrainingRun = await post("/training/run", {session_id, model_kind: "flat_neuro_fuzzy", seed: 42,
    split_seed: 42, training_seed: 42, normalization: "standard", validation_fraction: .2, test_fraction: .2,
    max_rules: 4, max_epochs: 2, learning_rate: .01, batch_size: 8, patience: null});
  expect(run.feature_columns).toEqual(["speed", "load"]);
  expect(run.evaluation_split).toBe("validation");
  expect(run.split.test_status).toBe("LOCKED_NOT_EVALUATED");
  save("source-run.json", run);
  await post("/close", {session_id});
  await page.setViewportSize({width: 1440, height: 960});
  await page.goto("/");
  let session = "";
  const base = () => `/${session}/training/${run.run_id}/expert-rules`;
  const panel = page.getByTestId("strict-expert-rules");
  const action = (name: string) => panel.locator(`[data-ruflex-action="expert_rules.${name}"]`);
  async function open(readOnly: boolean) {
    await page.getByLabel(label("Project path", "Папка проекта")).fill(path);
    await page.getByLabel(label("Read-only", "Только чтение"), {exact: true}).setChecked(readOnly);
    const receipt = page.waitForResponse(r => r.url() === api + "/open" && r.request().method() === "POST");
    await page.getByRole("button", {name: label("Open project", "Открыть проект"), exact: true}).click();
    const response = await receipt;
    expect(response.ok()).toBeTruthy();
    const project = await response.json();
    expect(project).toMatchObject({project_id: created.project_id, read_only: readOnly});
    session = project.session_id;
    const nav = page.getByRole("navigation", {name: label("Workbench navigation", "Разделы Studio")});
    await (ru ? nav.getByRole("button", {name: "Доказательства", exact: true}) : nav.getByTitle("EVIDENCE")).click();
    await expect(action("select_revision")).toBeEnabled();
  }
  const close = () => page.getByRole("button", {name: label("Close", "Закрыть"), exact: true}).click();
  await open(false);

  async function train(name: string, parent: string | null, epochs: number, lr: number) {
    await action("select_revision").selectOption(parent ?? "");
    await action("fine_tune_epochs").fill(String(epochs));
    await action("fine_tune_learning_rate").fill(String(lr));
    await action("fine_tune_batch_size").fill("8");
    await action("fine_tune_patience").fill("");
    if (!parent) await panel.getByTestId("expert-fine-tune-settings").screenshot({path: join(output, "01-settings.png")});
    const started = page.waitForResponse(r => r.url() === api + base() + "/jobs" && r.request().method() === "POST");
    await action("fine_tune").click();
    const response = await started;
    expect(response.status()).toBe(201);
    const initial: ProductJob = await response.json();
    const config = {learning_rate: lr, batch_size: 8, patience: null};
    expect(initial.request).toMatchObject({revision_id: parent, run_id: run.run_id, epochs, config});
    await expect(action("fine_tune")).toBeEnabled({timeout: 45_000});
    const job: ProductJob = await get(base() + "/jobs/" + initial.job_id);
    expect(job.status, job.error ?? "").toBe("succeeded");
    const revisionId = job.output.revision_id;
    await expect(action("select_revision")).toHaveValue(revisionId);
    const history: ExpertHistory = await get(base());
    const revision = history.revisions.find(r => r.revision_id === revisionId)!;
    expect(revision).toMatchObject({schema_version: 2, parent_revision_id: parent, rules: [], fine_tuning_config: config,
      source_run_id: run.run_id, fine_tuning_epochs: epochs, split_identity: run.split.split_identity});
    const progress = job.expert_training_progress!;
    expect(progress.summary).toEqual(revision.fine_tuning_summary);
    expect(progress.history).toHaveLength(epochs);
    await expect(panel.getByTestId("expert-job-progress")).toContainText(`${epochs} / ${epochs}`);
    await panel.getByTestId("expert-job-progress").screenshot({path: join(output, `progress-${name}.png`)});
    const validation = page.waitForResponse(r => r.url() === api + base() + "/validation" && r.request().method() === "POST");
    await action("validation").click();
    const batchResponse = await validation;
    expect(batchResponse.status()).toBe(201);
    const batch: ExpertBatch = await batchResponse.json();
    expect(batch).toMatchObject({kind: "validation", revision_id: revisionId, model_sha256: revision.model_sha256});
    const result = panel.getByTestId("expert-batch-result");
    await expect(result).toContainText(revisionId);
    await result.getByRole("table").first().screenshot({path: join(output, `validation-${name}.png`)});
    save(`job-${name}.json`, job);
    save(`validation-${name}.json`, batch);
    return {revision, job, batch};
  }

  const a = await train("A", null, 3, .005);
  const b = await train("B", a.revision.revision_id, 5, .002);
  expect(a.batch.case_ids).toEqual(b.batch.case_ids);
  expect(a.batch.case_ids.length).toBeGreaterThan(1);
  const pair = panel.getByTestId("expert-revision-comparison");
  await pair.locator("summary").first().click();
  await action("compare_baseline").selectOption(a.revision.revision_id);
  await action("compare_candidate").selectOption(b.revision.revision_id);
  const compared = page.waitForResponse(r => r.url().startsWith(api + base() + "/compare?"));
  await action("compare_versions").click();
  const compareResponse = await compared;
  expect(compareResponse.ok()).toBeTruthy();
  const comparison = await compareResponse.json();
  expect(comparison.baseline.model_sha256).toBe(a.revision.model_sha256);
  expect(comparison.candidate.model_sha256).toBe(b.revision.model_sha256);
  expect(comparison.native_changes.length).toBeGreaterThan(0);
  save("comparison.json", comparison);
  const result = pair.getByTestId("expert-revision-comparison-result");
  const tensors = result.getByRole("heading", {name: /Native parameter changes|Изменения обученных параметров/});
  await expect(tensors).toBeVisible();
  await tensors.evaluate(el => el.scrollIntoView({block: "start"}));
  await page.screenshot({path: join(output, "04-tensors.png")});
  const downloading = page.waitForEvent("download");
  await action("package_export").click();
  const download = await downloading;
  expect(download.suggestedFilename()).toBe(`expert-version-${b.revision.revision_id}.zip`);
  const archive = join(output, "version-B.zip");
  await download.saveAs(archive);
  const verifying = page.waitForResponse(r => r.url().endsWith("/expert-rules/verify-package"));
  await action("package_verify").setInputFiles(archive);
  const verifiedResponse = await verifying;
  expect(verifiedResponse.ok()).toBeTruthy();
  const verified = await verifiedResponse.json();
  expect(verified).toMatchObject({valid: true, integrity_verified: true, revision_id: b.revision.revision_id,
    source_run_id: run.run_id, sha256: sha(readFileSync(archive))});
  const before = await get(`/${session}/integrity`);
  expect(before.status).toBe("PASS");
  await close();
  await open(true);
  await expect(action("fine_tune")).toBeDisabled();
  for (const stage of [a, b]) expect(await get(base() + "/jobs/" + stage.job.job_id)).toEqual(stage.job);
  const after = await get(`/${session}/integrity`);
  expect(after.status).toBe("PASS");
  const history: ExpertHistory = await get(base());
  expect(history.revisions.map(r => r.revision_id).sort()).toEqual([a.revision.revision_id, b.revision.revision_id].sort());
  const finalTest = await page.request.get(api + `/${session}/analyses/final-test/latest`);
  expect(finalTest.status()).toBe(404);
  expect(await finalTest.json()).toMatchObject({detail: "No final-test evaluation exists in this project."});
  save("integrity.json", {before_close: before, after_reopen_read_only: after});
  await close();
  const stages = [a, b].map(({revision, job, batch}) => ({
    revision_id: revision.revision_id, parent_revision_id: revision.parent_revision_id, job_id: job.job_id,
    model_sha256: revision.model_sha256, requested_epochs: revision.fine_tuning_epochs, ...revision.fine_tuning_config,
    ...job.expert_training_progress!.summary, validation_batch_id: batch.batch_id, validation_metrics: batch.final_metrics,
  }));
  save("receipt.json", {synthetic: true, project_id: created.project_id, run_id: run.run_id, csv_sha256: sha(csv),
    split_identity: run.split.split_identity, preprocessing_sha256: run.preprocessing_artifact_sha256,
    stages, validation_rows: a.batch.case_ids.length, changed_tensors: comparison.native_changes.length,
    export: verified, integrity: after.status, test_status: run.split.test_status, saved_final_test_http: finalTest.status()});
  const keys = Object.keys(stages[0].validation_metrics!);
  const report = ["# Синтетическая регрессия · результаты репетиции", "",
    "80 строк. Две сохранённые версии на одном разбиении. Исходная модель — 2 эпохи, LR 0.01.",
    "", "| Показатель | A | B |", "|---|---|---|",
    ...["revision_id", "job_id", "requested_epochs", "epochs_ran", "learning_rate", "batch_size", "best_epoch",
      "validation_loss", "validation_batch_id"].map(k => `| ${k} | ${Reflect.get(stages[0], k)} | ${Reflect.get(stages[1], k)} |`),
    ...keys.map(k => `| VALIDATION ${k} | ${a.batch.final_metrics![k]} | ${b.batch.final_metrics![k]} |`), "",
    `VALIDATION: ${a.batch.case_ids.length} одинаковых строк. Изменения параметров: ${comparison.native_changes.length} адресов.`,
    `Проверка версии B: ${verified.sha256}. Целостность после открытия: ${after.status}. TEST закрыт.`, ""];
  writeFileSync(join(output, "RESULTS_RU.md"), report.join("\n"), {flag: "wx"});
});
