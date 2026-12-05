import { expect, test } from "@playwright/test";
import { readFile } from "node:fs/promises";

const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const label = (english: string, russian: string) => ru ? russian : english;

for (const theme of ["dark", "light"] as const) {
  test(`original to empty-bound continuation, recovery and read-only inference (${theme})`, async ({page}, testInfo) => {
    test.setTimeout(120_000);
    const path = testInfo.outputPath("root-continuation");
    const api = "http://127.0.0.1:8010/api/projects";
    async function post(suffix: string, data: object) {
      const response = await page.request.post(api + suffix, {data});
      expect(response.ok(), await response.text()).toBeTruthy();
      return response.status() === 204 ? undefined : response.json();
    }
    const project = await post("", {path, name: "Root continuation"});
    const session_id = project.session_id;
    await post("/dataset/confirm", {session_id, target: "target", task: "regression",
      csv_text: "x,target\n" + Array.from({length: 40}, (_, i) => `${i / 40},${i / 80}\n`).join("")});
    const run = await post("/training/run", {session_id, model_kind: "flat_neuro_fuzzy", max_epochs: 2, seed: 42});
    await post("/close", {session_id});
    const url = (session: string) => `${api}/${session}/training/${run.run_id}/expert-rules`;
    let currentSession = "";
    async function open(readOnly = false) {
      await page.getByLabel(label("Project path", "Папка проекта")).fill(path);
      if (readOnly) await page.getByLabel(label("Read-only", "Только чтение"), {exact: true}).check();
      const opened = page.waitForResponse(response => response.url() === api + "/open" && response.request().method() === "POST");
      await page.getByRole("button", {name: label("Open project", "Открыть проект"), exact: true}).click();
      const response = await opened;
      expect(response.ok(), await response.text()).toBeTruthy();
      const receipt = await response.json();
      expect(receipt.read_only).toBe(readOnly);
      currentSession = receipt.session_id;
      const navigation = page.getByRole("navigation", {name: label("Workbench navigation", "Разделы Studio")});
      await (ru ? navigation.getByRole("button", {name: "Доказательства", exact: true}) : navigation.getByTitle("EVIDENCE")).click();
    }
    async function history() {
      const response = await page.request.get(url(currentSession));
      expect(response.ok(), await response.text()).toBeTruthy();
      return response.json();
    }
    async function job(id: string) {
      const response = await page.request.get(`${url(currentSession)}/jobs/${id}`);
      expect(response.ok(), await response.text()).toBeTruthy();
      return response.json();
    }
    const nativeResponses = new Map<string, string>();
    page.on("response", async response => {
      const target = new URL(response.url());
      if (response.ok() && target.pathname.endsWith("/expert-rules/native-rules")) {
        const raw = await response.text();
        nativeResponses.set(response.url(), raw);
      }
    });
    await page.addInitScript(value => localStorage.setItem("ruflex.theme", value), theme);
    await page.goto("/");
    await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme", theme);
    await open();
    const panel = page.getByTestId("strict-expert-rules");
    const action = (suffix: string) => panel.locator(`[data-ruflex-action="expert_rules.${suffix}"]`);
    const selection = action("select_revision");
    const start = action("fine_tune");
    const form = panel.getByTestId("expert-fine-tune-settings");
    const native = panel.getByTestId("native-trained-rules");
    const pair = panel.getByTestId("expert-revision-comparison");
    const pairResult = pair.getByTestId("expert-revision-comparison-result");
    const close = async () => {
      await page.getByRole("button", {name: label("Close", "Закрыть"), exact: true}).click();
      await expect(panel).toHaveCount(0);
    };
    await expect(selection.locator("option")).toHaveCount(1);
    await selection.selectOption("");
    await expect(selection.locator("option:checked")).toHaveText(label("Original model", "Исходная модель"));
    await expect(action("save")).toBeDisabled();
    await expect(action("fine_tune_learning_rate")).toHaveValue(String(run.learning_rate));
    await expect(action("fine_tune_batch_size")).toHaveValue(String(run.batch_size));
    await expect(action("fine_tune_patience")).toHaveValue(run.patience == null ? "" : String(run.patience));
    await expect(start).toHaveText(label("Continue training", "Продолжить обучение"));
    await expect(start).toBeEnabled();
    const requests: any[] = [];
    let firstJobId = "";
    await page.route("**/expert-rules/jobs", async route => {
      if (route.request().method() !== "POST") return route.continue();
      requests.push(route.request().postDataJSON());
      if (requests.length === 1) {
        const response = await route.fetch();
        expect(response.status(), await response.text()).toBe(201);
        const receipt = await response.json();
        firstJobId = receipt.job_id;
        expect(receipt.request.revision_id).toBeNull();
        await route.abort("failed");
      } else await route.continue();
    });
    await form.evaluate(element => { element.dispatchEvent(new Event("submit", {bubbles: true, cancelable: true}));
      element.dispatchEvent(new Event("submit", {bubbles: true, cancelable: true})); });
    const recover = panel.getByRole("button", {name: label("Recover exact request", "Восстановить тот же запрос")});
    await expect(recover).toBeVisible();
    expect(requests).toHaveLength(1);
    expect(requests[0]).toMatchObject({revision_id: null, epochs: 1, request_id: firstJobId,
      config: {learning_rate: run.learning_rate, batch_size: run.batch_size, patience: run.patience}});
    await close();
    await open();
    await expect(recover).toBeEnabled();
    const recoveredResponse = page.waitForResponse(response => response.request().method() === "POST" && response.url().endsWith("/expert-rules/jobs"));
    await recover.click();
    const recovered = await recoveredResponse;
    expect(recovered.ok(), await recovered.text()).toBeTruthy();
    expect((await recovered.json()).job_id).toBe(firstJobId);
    expect(requests).toHaveLength(2);
    expect(requests[1]).toEqual(requests[0]);
    await expect.poll(async () => (await job(firstJobId)).status).toBe("succeeded");
    await expect(selection.locator("option")).toHaveCount(2);
    await expect(start).toBeEnabled();
    const progress = panel.getByTestId("expert-job-progress");
    await expect(progress).toContainText(firstJobId);
    await expect(progress).toContainText("1 / 1");
    await expect(progress.getByRole("listitem")).toHaveCount(1);
    const childId = (await job(firstJobId)).output.revision_id;
    const firstHistory = await history();
    expect(firstHistory.revisions).toHaveLength(1);
    const child = firstHistory.revisions[0];
    expect(child).toMatchObject({schema_version: 2, revision_id: childId, parent_revision_id: null,
      source_run_id: run.run_id, rules: [], fine_tuning_config: requests[0].config});
    expect(child.model_sha256).not.toBe(run.model_artifact_sha256);
    await selection.selectOption(childId);
    await expect(selection.locator("option:checked")).toContainText(label("Fine-tuning without mandatory bounds", "Дообучение без обязательных границ"));
    await expect(action("save")).toBeDisabled();
    await expect(panel.getByLabel(label("Bound value", "Значение границы"))).toHaveCount(0);
    // A second child is explicitly bound to the selected UUID, not the source root.
    await action("fine_tune_epochs").fill("2");
    await action("fine_tune_learning_rate").fill("0.004");
    await action("fine_tune_batch_size").fill("7");
    await action("fine_tune_patience").fill("");
    let releasePoll!: () => void;
    const gate = new Promise<void>(resolve => { releasePoll = resolve; });
    await page.route("**/expert-rules/jobs/*", async route => {
      if (route.request().method() === "GET") await gate;
      await route.continue();
    });
    const secondResponse = page.waitForResponse(response => response.request().method() === "POST" && response.url().endsWith("/expert-rules/jobs"));
    await start.click();
    const second = await secondResponse;
    expect(second.ok(), await second.text()).toBeTruthy();
    const secondJob = await second.json();
    try {
      expect(secondJob.expert_training_progress.completed_epochs).toBe(0);
      await expect(progress).toContainText("0 / 2");
      await expect(progress).toContainText(childId);
      await expect(progress).toContainText(label("QUEUED", "Ожидает запуска"));
    } finally { releasePoll(); }
    expect(requests[2]).toMatchObject({revision_id: childId, epochs: 2, config: {learning_rate: .004, batch_size: 7, patience: null}});
    await expect.poll(async () => (await job(secondJob.job_id)).status).toBe("succeeded");
    await expect(selection.locator("option")).toHaveCount(3);
    await expect(start).toBeEnabled();
    const terminal = await job(secondJob.job_id);
    const grandId = terminal.output.revision_id;
    async function assertTerminal(view: typeof progress) {
      await expect(view).toContainText(grandId);
      await expect(view).toContainText("2 / 2");
      await expect(view).toContainText("LR 0.004");
      await expect(view).toContainText(label("Best epoch", "Лучшая эпоха") + " " + terminal.expert_training_progress.best_epoch);
      for (const row of terminal.expert_training_progress.history) {
        await expect(view.getByRole("listitem").nth(row.epoch - 1)).toContainText(
          `TRAIN ${row.train_loss} · VALIDATION ${row.validation_loss}`);
      }
    }
    await assertTerminal(progress);
    const grand = (await history()).revisions.find((item: any) => item.revision_id === grandId);
    expect(grand).toMatchObject({schema_version: 2, parent_revision_id: childId, source_run_id: run.run_id,
      rules: [], fine_tuning_config: requests[2].config});
    expect(grand.model_sha256).not.toBe(child.model_sha256);
    await selection.selectOption(grandId);
    const field = panel.getByLabel("x", {exact: true});
    await field.fill("0.8");
    const predictionResponse = page.waitForResponse(response => response.request().method() === "POST" && response.url().endsWith("/expert-rules/predict"));
    await action("predict").click();
    const prediction = await predictionResponse;
    expect(prediction.ok(), await prediction.text()).toBeTruthy();
    const savedPrediction = await prediction.json();
    expect(savedPrediction).toMatchObject({revision_id: grandId, model_sha256: grand.model_sha256, matched_rule_ids: []});
    expect(savedPrediction.base_prediction).toBe(savedPrediction.final_prediction);
    await expect(panel.locator("tbody tr")).toHaveCount(1);
    await pair.locator("summary").first().click();
    await action("compare_baseline").selectOption(childId);
    await action("compare_candidate").selectOption(grandId);
    await action("compare_versions").click();
    await expect(pairResult).toContainText(label("No mandatory bound changes.", "Обязательные границы не изменились."));
    await expect(selection).toHaveValue(grandId);
    const downloadNative = async () => {
      await native.locator("summary").first().click();
      const nativeURL = `${url(currentSession)}/native-rules?revision_id=${grandId}`;
      await expect.poll(() => nativeResponses.has(nativeURL)).toBe(true);
      const downloadEvent = page.waitForEvent("download");
      await action("native_rules_export").click();
      const download = await downloadEvent;
      expect(download.suggestedFilename()).toBe(`native-rules-${run.run_id}-${grandId}.json`);
      const bytes = await readFile((await download.path())!, "utf8");
      expect(bytes).toBe(nativeResponses.get(nativeURL));
      expect(JSON.parse(bytes)).toMatchObject({source_run_id: run.run_id, revision_id: grandId, model_sha256: grand.model_sha256});
    };
    await downloadNative();
    const downloadEvent = page.waitForEvent("download");
    await action("package_export").click();
    const archive = await downloadEvent;
    expect(archive.suggestedFilename()).toBe(`expert-version-${grandId}.zip`);
    await action("package_verify").setInputFiles((await archive.path())!);
    await expect(panel).toContainText(label("Package verified", "Пакет проверен"));
    await close();
    await open(true);
    await expect(selection.locator("option")).toHaveCount(3);
    await selection.selectOption(grandId);
    const savedJob = panel.getByTestId("expert-saved-job");
    await savedJob.locator("summary").click();
    await action("history_job_id").fill(secondJob.job_id);
    await action("inspect_job").click();
    const savedProgress = savedJob.getByTestId("expert-job-progress");
    await assertTerminal(savedProgress);
    expect(requests).toHaveLength(3);
    await expect(start).toBeDisabled();
    await expect(action("save")).toBeDisabled();
    await expect(action("package_export")).toBeEnabled();
    await expect(panel.locator("tbody tr")).toHaveCount(1);
    await field.fill("0.8");
    await action("inference").click();
    const preview = panel.getByTestId("expert-inference-result");
    await expect(preview).toContainText(grandId);
    await expect(preview).toContainText(String(savedPrediction.final_prediction));
    await expect(panel.locator("tbody tr")).toHaveCount(1);
    const reopenedHistory = await history();
    expect(reopenedHistory.predictions).toEqual([savedPrediction]);
    expect(reopenedHistory.revisions).toHaveLength(2);
    await downloadNative();
    await pair.locator("summary").first().click();
    await action("compare_baseline").selectOption(childId);
    await action("compare_candidate").selectOption(grandId);
    await action("compare_versions").click();
    await expect(pairResult).toContainText(label("No mandatory bound changes.", "Обязательные границы не изменились."));
    await page.setViewportSize({width: 900, height: 900});
    if (await page.getByRole("button", {name: label("Hide properties", "Скрыть свойства"), exact: true}).isVisible()) await page.getByRole("button", {name: label("Hide properties", "Скрыть свойства"), exact: true}).click();
    for (const locator of [form, native, pair, pairResult, preview, savedProgress]) {
      await expect.poll(() => locator.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    }
    await savedProgress.screenshot({path: testInfo.outputPath(`saved-progress-${theme}-narrow.png`)});
    await page.screenshot({path: testInfo.outputPath(`root-continuation-${theme}-narrow.png`), fullPage: true});
    await close();
  });
}
