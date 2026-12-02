import { expect, test, type Page, type TestInfo } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { openTrainingSettings } from "./helpers/trainingSettings";

const families = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "mlp", "flat_neuro_fuzzy"] as const;
const extraMethods: Record<string, string[]> = {
  logistic_regression: ["shap"], decision_tree: ["tree_shap"], random_forest: ["shap"],
  gradient_boosting: ["tree_shap"], mlp: ["shap"], flat_neuro_fuzzy: ["integrated_gradients", "gradient_shap"],
};
const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const label = (en: string, russian: string) => ru ? russian : en;
const nav = (page: Page, name: string) => {
  const navigation = page.getByRole("navigation", { name: label("Workbench navigation", "Разделы Studio") });
  const titles: Record<string, string> = { "Данные": "DATA", "Обучение": "STUDIES", "Анализ": "ANALYSES", "Доказательства": "EVIDENCE" };
  return ru ? navigation.getByRole("button", { name, exact: true }) : navigation.getByTitle(titles[name], { exact: true });
};

async function readSaved(page: Page, sessionId: string, route: string) {
  const response = await page.request.get(`http://127.0.0.1:8010/api/projects/${sessionId}/${route}`);
  expect(response.status(), await response.text()).toBe(200);
  return response.json();
}

async function expectSavedJob(page: Page, sessionId: string, jobId: string, kind: "explanation_generation" | "explanation_check") {
  const job = page.getByTestId("explanation-job");
  await expect(job).toHaveAttribute("data-job-id", jobId);
  await expect(job).toHaveAttribute("data-state", "succeeded", { timeout: 30_000 });
  // StatusBadge has an aria-hidden decorative dot in its textContent.
  // Scope the exact localized label to this job's visible success badge, not
  // to a loose substring elsewhere on the page. The technical state above
  // and the independently persisted job below remain separate assertions.
  const message = kind === "explanation_generation" ? label("Explanation saved", "Объяснение сохранено") : label("Check saved", "Проверка сохранена");
  const badge = job.locator(".status-badge.status-success");
  await expect(badge).toBeVisible();
  await expect(badge.locator('span[aria-hidden="true"]')).toHaveText("●");
  await expect(badge).toHaveText(`●${message}`);
  const saved = await readSaved(page, sessionId, `evidence/explanation-jobs/${jobId}`);
  expect(saved.job_id).toBe(jobId);
  expect(saved.kind).toBe(kind);
  expect(saved.status).toBe("succeeded");
  return saved;
}

function uploadedCsv(task: "regression" | "binary_classification"): string {
  const rows = ["sample_id,temperature,torque,mode,excluded_hint,target"];
  for (let index = 0; index < 96; index += 1) {
    const temperature = 10 + (index * 7) % 43;
    const torque = 20 + (index * 11) % 53;
    const mode = index % 3 === 0 ? "service" : "normal";
    const score = temperature * .4 + torque * .6 + (mode === "service" ? 2 : 0);
    rows.push(`sample-${index},${index % 13 === 0 ? "" : temperature},${torque},${mode},${index},${task === "regression" ? score.toFixed(3) : Number(score >= 38)}`);
  }
  return rows.join("\n");
}

async function capture(page: Page, testInfo: TestInfo, name: string) {
  await testInfo.attach(name, { body: await page.screenshot({ animations: "disabled" }), contentType: "image/png" });
  if (process.env.RUFLEX_CAPTURE_MODEL_SCREENSHOTS === "1") {
    const folder = resolve("..", "docs", "qa", "screenshots", "model-matrix");
    mkdirSync(folder, { recursive: true });
    await page.screenshot({ path: join(folder, `${name}.png`), animations: "disabled" });
  }
}

async function createProject(page: Page, path: string, practice: boolean) {
  await page.goto("/");
  await page.getByLabel(label("Project path", "Папка проекта")).fill(path);
  await page.getByLabel(label("Project name", "Название проекта")).fill("Проверка моделей на учебных данных");
  await page.getByLabel(label("New project type", "Тип нового проекта")).selectOption(practice ? "practice" : "empty");
  const response = page.waitForResponse((item) => item.url().endsWith("/api/projects") && item.request().method() === "POST");
  await page.getByRole("button", { name: label("Create project", "Создать проект"), exact: true }).click();
  expect((await response).status()).toBe(201);
  return (await (await response).json()).session_id as string;
}

async function importUserCsv(page: Page, task: "regression" | "binary_classification") {
  await nav(page, "Данные").click();
  const inspected = page.waitForResponse((item) => item.url().endsWith("/api/projects/dataset/import/inspect") && item.request().method() === "POST");
  await page.getByLabel(label("Dataset CSV or XLSX file", "Файл CSV или XLSX")).setInputFiles({ name: "measurements.csv", mimeType: "text/csv", buffer: Buffer.from(uploadedCsv(task)) });
  expect((await inspected).status()).toBe(200);
  await page.getByLabel(label("Target", "Целевой столбец"), { exact: true }).selectOption("target");
  await page.getByLabel(label("Task", "Задача"), { exact: true }).selectOption(task);
  await page.getByLabel(label("Role for sample_id", "Роль столбца sample_id")).selectOption("id");
  await page.getByLabel(label("Role for excluded_hint", "Роль столбца excluded_hint")).selectOption("excluded");
  const imported = page.waitForResponse((item) => item.url().endsWith("/api/projects/dataset/import") && item.request().method() === "POST");
  await page.locator('[data-ruflex-action="dataset.continue"]').click();
  expect((await imported).status()).toBe(200);
  const contract = (await (await imported).json()).contract;
  expect(contract.feature_columns).toEqual(["temperature", "torque", "mode"]);
  expect(contract.id_columns).toEqual(["sample_id"]);
  expect(contract.excluded_columns).toEqual(["excluded_hint"]);
  await expect(page.getByLabel(label("Training model", "Модель для обучения"))).toBeVisible();
  return contract;
}

test.describe("each catalog model has a real Russian user route", () => {
  test.skip(process.env.VITE_RUFLEX_UI_LANG !== "ru", "Run the user matrix with VITE_RUFLEX_UI_LANG=ru");
  for (const task of ["binary_classification", "regression"] as const) {
    for (const family of families) {
      const model = task === "regression" && family === "logistic_regression" ? "linear_regression" : family;
      test(`${task} / ${model}: data → fit → validation → explanation → final test → reopen`, async ({ page }, testInfo) => {
        test.setTimeout(180_000);
        await page.setViewportSize({ width: 1280, height: 850 });
        const browserErrors: string[] = [];
        page.on("pageerror", (error) => browserErrors.push(error.message));
        const path = join(tmpdir(), `ruflex-model-matrix-${task}-${model}-${Date.now()}`);
        const sessionId = await createProject(page, path, task === "binary_classification");
        if (task === "regression") {
          await importUserCsv(page, task);
          await nav(page, "Обучение").click();
        }
        const selector = page.getByLabel("Модель для обучения");
        await expect(selector).toBeEnabled();
        await selector.selectOption(model);
        await expect(page.getByTestId("training-settings")).not.toHaveAttribute("open", "");
        if (family !== "logistic_regression" && family !== "decision_tree") await openTrainingSettings(page);
        if (family === "flat_neuro_fuzzy" || family === "mlp") await page.getByLabel("Эпохи", { exact: true }).fill("8");
        if (family === "flat_neuro_fuzzy") await page.getByLabel("Правил на слой").fill("4");
        if (family === "mlp") await page.getByLabel("Нейронов в скрытом слое").fill("8");
        if (family === "random_forest" || family === "gradient_boosting") await page.getByLabel("Число деревьев").fill("8");
        const fitted = page.waitForResponse((item) => item.url().endsWith("/api/projects/training/run") && item.request().method() === "POST");
        await page.locator('[data-ruflex-action="training.run"]').click();
        const fitResponse = await fitted;
        expect(fitResponse.status(), await fitResponse.text()).toBe(201);
        const run = await fitResponse.json();
        expect(run.model_kind).toBe(model);
        expect(run.task).toBe(task);
        expect(run.split.test_status).toBe("LOCKED_NOT_EVALUATED");
        expect(run.validation_metrics[task === "regression" ? "rmse" : "f1"]).toEqual(expect.any(Number));
        await expect(page.getByTestId("trained-model-name")).toBeVisible();
        await expect(page.locator('[data-ruflex-action="training.run"]')).toBeEnabled();
        if (await page.getByTestId("training-settings").getAttribute("open") !== null) await page.getByTestId("training-settings").locator("summary").first().click();
        if (task === "binary_classification") await capture(page, testInfo, `trained-${model}`);
        await page.getByRole("button", { name: "Перейти к анализу", exact: true }).click();
        const evaluated = page.waitForResponse((item) => item.url().endsWith("/api/projects/analyses/evaluations") && item.request().method() === "POST");
        await page.locator('[data-ruflex-action="evaluation.save"]').click();
        expect((await evaluated).status()).toBe(201);
        const evaluation = await (await evaluated).json();
        expect(evaluation.run_id).toBe(run.run_id);
        if (task === "binary_classification") {
          const threshold = page.waitForResponse((item) => item.url().endsWith("/api/projects/analyses/thresholds") && item.request().method() === "POST");
          await page.locator('[data-ruflex-action="threshold.select"]').click();
          expect((await threshold).status()).toBe(201);
        }
        await nav(page, "Доказательства").click();
        const methods = ["occlusion", ...(task === "binary_classification" ? extraMethods[family] : [])];
        let lastExplanationId: string | null = null;
        const checks: Array<{ method: string; status: string | null; explanation_id: string; check_id: string; generation_job_id: string; check_job_id: string }> = [];
        for (const method of methods) {
          await page.getByLabel("Метод объяснения").selectOption(method);
          const generationStarted = page.waitForResponse((item) => item.url().endsWith("/api/projects/evidence/explanation-jobs") && item.request().method() === "POST");
          await page.locator('[data-ruflex-action="explanation.generate"]').click();
          const generationJob = await (await generationStarted).json();
          expect((await generationStarted).status()).toBe(202);
          const completedGeneration = await expectSavedJob(page, sessionId, generationJob.job_id, "explanation_generation");
          const saved = await page.request.get(`http://127.0.0.1:8010/api/projects/${sessionId}/evidence/explanations/latest`);
          expect(saved.status()).toBe(200);
          const explanation = await saved.json();
          expect(explanation.explanation_id).toBe(completedGeneration.output.explanation_id);
          expect(explanation.run_id).toBe(run.run_id);
          expect(explanation.family).toBe(method);
          expect(explanation.explanation_id).not.toBe(lastExplanationId);
          lastExplanationId = explanation.explanation_id;
          await expect(page.getByTestId("explanation-attribution-chart").locator(".attribution-chart-row")).toHaveCount(run.feature_columns.length);
          const checkStarted = page.waitForResponse((item) => item.url().endsWith("/api/projects/evidence/explanation-check-jobs") && item.request().method() === "POST");
          await page.locator('[data-ruflex-action="explanation.check"]').click();
          const checkJob = await (await checkStarted).json();
          expect((await checkStarted).status()).toBe(202);
          const completedCheck = await expectSavedJob(page, sessionId, checkJob.job_id, "explanation_check");
          await expect(page.getByTestId("explanation-check-status")).toHaveAttribute("data-status", /^(PASSED_AVAILABLE_CHECKS|WARNING)$/, { timeout: 30_000 });
          const savedCheck = await readSaved(page, sessionId, `evidence/explanation-checks/${completedCheck.output.check_id}`);
          expect(savedCheck.explanation_id).toBe(explanation.explanation_id);
          expect(savedCheck.check_id).toBe(completedCheck.output.check_id);
          expect(savedCheck.status).toBe(await page.getByTestId("explanation-check-status").getAttribute("data-status"));
          checks.push({ method, status: savedCheck.status, explanation_id: explanation.explanation_id, check_id: savedCheck.check_id, generation_job_id: generationJob.job_id, check_job_id: checkJob.job_id });
        }
        await nav(page, "Анализ").click();
        await expect(page.getByRole("heading", { name: "Финальный тест закрыт", exact: true })).toBeVisible();
        await page.locator(".final-test-confirm input").check();
        const finalTest = page.waitForResponse((item) => item.url().endsWith("/api/projects/analyses/final-test") && item.request().method() === "POST");
        await page.locator('[data-ruflex-action="final_test.execute"]').click();
        expect((await finalTest).status()).toBe(201);
        const finalEvidence = await (await finalTest).json();
        expect(finalEvidence.run_id).toBe(run.run_id);
        expect(finalEvidence.evaluation_id).toBe(evaluation.evaluation_id);
        await expect(page.getByRole("heading", { name: "Результат финального теста сохранён отдельно" })).toBeVisible();
        await page.getByRole("button", { name: "Закрыть", exact: true }).click();
        await page.getByLabel("Папка проекта").fill(path);
        const reopened = page.waitForResponse((item) => item.url().endsWith("/api/projects/open") && item.request().method() === "POST");
        await page.getByRole("button", { name: "Открыть проект", exact: true }).click();
        const reopenedSessionId = (await (await reopened).json()).session_id;
        await nav(page, "Обучение").click();
        await expect(selector).toHaveValue(model);
        await expect(page.locator('[data-ruflex-action="training.run"]')).toBeDisabled();
        await expect(page.getByText(/Финальный тест для этого набора уже открыт/)).toBeVisible();
        const reopenedRun = await page.request.get(`http://127.0.0.1:8010/api/projects/${reopenedSessionId}/training/latest`);
        expect((await reopenedRun.json()).model_artifact_sha256).toBe(run.model_artifact_sha256);
        await nav(page, "Доказательства").click();
        await expect(page.getByTestId("explanation-attribution-chart")).toBeVisible();
        const reopenedExplanation = await page.request.get(`http://127.0.0.1:8010/api/projects/${reopenedSessionId}/evidence/explanations/latest`);
        expect((await reopenedExplanation.json()).explanation_id).toBe(lastExplanationId);
        await nav(page, "Анализ").click();
        await expect(page.getByRole("heading", { name: "Результат финального теста сохранён отдельно" })).toBeVisible();
        expect(await readSaved(page, reopenedSessionId, `analyses/final-test/${finalEvidence.final_test_id}`)).toEqual(finalEvidence);
        for (const check of checks) {
          const persistedCheck = await readSaved(page, reopenedSessionId, `evidence/explanation-checks/${check.check_id}`);
          expect(persistedCheck.explanation_id).toBe(check.explanation_id);
          expect(persistedCheck.status).toBe(check.status);
        }
        await testInfo.attach("persisted-model-route.json", { body: JSON.stringify({ model, task, run_id: run.run_id, model_artifact_sha256: run.model_artifact_sha256, metrics: run.validation_metrics, methods, checks, final_test_id: finalEvidence.final_test_id, reopen_verified: true, fixture_only: true }, null, 2), contentType: "application/json" });
        expect(browserErrors).toEqual([]);
      });
    }
  }
});

test("three-row schema example can be replaced explicitly with the full practice dataset", async ({ page }) => {
  test.skip(process.env.VITE_RUFLEX_UI_LANG !== "ru", "Run with VITE_RUFLEX_UI_LANG=ru");
  const path = join(tmpdir(), `ruflex-small-data-recovery-${Date.now()}`);
  await createProject(page, path, false);
  await nav(page, "Данные").click();
  await page.getByLabel("Данные CSV").fill("x,target\n10,0\n20,1\n30,1\n");
  await page.locator('[data-ruflex-action="dataset.inspect"]').click();
  await page.locator('[data-ruflex-action="dataset.confirm"]').click();
  await nav(page, "Обучение").click();
  await expect(page.getByTestId("training-small-dataset")).toBeVisible();
  await page.getByLabel("Модель для обучения").selectOption("decision_tree");
  await page.locator('[data-ruflex-action="training.run"]').click();
  await expect(page.getByRole("alert")).toContainText("В обучающей выборке остался только один класс");
  await expect(page.getByTestId("training-run-recovery")).toHaveCount(0);
  await page.getByRole("button", { name: "Перейти к данным", exact: true }).click();
  await page.getByRole("button", { name: "Загрузить учебные данные (80 строк)", exact: true }).click();
  await page.locator('[data-ruflex-action="dataset.inspect"]').click();
  await page.locator('[data-ruflex-action="dataset.confirm"]').click();
  await nav(page, "Обучение").click();
  await expect(page.getByTestId("training-small-dataset")).toHaveCount(0);
  await page.getByLabel("Модель для обучения").selectOption("decision_tree");
  const fitted = page.waitForResponse((item) => item.url().endsWith("/api/projects/training/run") && item.request().method() === "POST");
  await page.locator('[data-ruflex-action="training.run"]').click();
  expect((await fitted).status()).toBe(201);
  await page.getByLabel("Модель для обучения").selectOption("mlp");
  await expect(page.getByText("Показан предыдущий результат. Модель, выбранная в настройках, ещё не обучена.")).toBeVisible();
  await expect(page.getByTestId("trained-model-name")).toContainText("Дерево решений");
});

test("an uploaded XLSX trains a classifier with categories and missing values and reopens unchanged", async ({ page }, testInfo) => {
  test.skip(process.env.VITE_RUFLEX_UI_LANG !== "ru", "Run with VITE_RUFLEX_UI_LANG=ru");
  test.setTimeout(90_000);
  const repoRoot = resolve("..");
  const python = process.env.RUFLEX_PYTHON ?? (existsSync(resolve(repoRoot, ".venv/bin/python")) ? resolve(repoRoot, ".venv/bin/python") : "python3");
  const script = [
    "from io import BytesIO", "import base64", "from openpyxl import Workbook",
    "book = Workbook()", "sheet = book.active", "sheet.append(['sample_id', 'temperature', 'torque', 'mode', 'target'])",
    "for index in range(96):\n    temperature = 10 + (index * 7) % 43\n    torque = 20 + (index * 11) % 53\n    sheet.append([f'sample-{index}', None if index % 13 == 0 else temperature, torque, 'service' if index % 3 == 0 else 'normal', int(temperature * .4 + torque * .6 >= 38)])",
    "buffer = BytesIO()", "book.save(buffer)", "print(base64.b64encode(buffer.getvalue()).decode())",
  ].join("\n");
  const buffer = Buffer.from(execFileSync(python, ["-c", script], { encoding: "utf8" }).trim(), "base64");
  const path = join(tmpdir(), `ruflex-xlsx-classifier-${Date.now()}`);
  const initialSessionId = await createProject(page, path, false);
  await nav(page, "Данные").click();
  await page.getByLabel("Файл CSV или XLSX").setInputFiles({ name: "measurements.xlsx", mimeType: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", buffer });
  await expect(page.getByLabel("Целевой столбец", { exact: true }).locator('option[value="target"]')).toHaveCount(1);
  await page.getByLabel("Целевой столбец", { exact: true }).selectOption("target");
  await page.getByLabel("Роль столбца sample_id").selectOption("id");
  const imported = page.waitForResponse((item) => item.url().endsWith("/api/projects/dataset/import") && item.request().method() === "POST");
  await page.locator('[data-ruflex-action="dataset.import.confirm"]').click();
  expect((await imported).status()).toBe(200);
  const frozenContract = (await (await imported).json()).contract;
  expect(frozenContract.source_format).toBe("xlsx");
  expect(frozenContract.feature_columns).toEqual(["temperature", "torque", "mode"]);
  await capture(page, testInfo, "uploaded-xlsx");
  await nav(page, "Обучение").click();
  await page.getByLabel("Модель для обучения").selectOption("decision_tree");
  const fitted = page.waitForResponse((item) => item.url().endsWith("/api/projects/training/run") && item.request().method() === "POST");
  await page.locator('[data-ruflex-action="training.run"]').click();
  expect((await fitted).status()).toBe(201);
  const run = await (await fitted).json();
  expect(run.feature_columns).toEqual(frozenContract.feature_columns);
  expect(run.validation_metrics.f1).toEqual(expect.any(Number));
  await page.getByRole("button", { name: "Объяснить прогноз", exact: true }).click();
  await expect(page.getByTestId("run-capability-negotiation")).toContainText("occlusion");
  const generationStarted = page.waitForResponse(item => item.url().endsWith("/api/projects/evidence/explanation-jobs") && item.request().method() === "POST");
  await page.locator('[data-ruflex-action="explanation.generate"]').click();
  expect((await generationStarted).status()).toBe(202);
  const generation = await (await generationStarted).json();
  const completed = await expectSavedJob(page, initialSessionId, generation.job_id, "explanation_generation");
  const explanation = await readSaved(page, initialSessionId, `evidence/explanations/${completed.output.explanation_id}`);
  expect(explanation.run_id).toBe(run.run_id);
  expect(explanation.family).toBe("occlusion");
  await expect(page.getByTestId("explanation-attribution-chart").locator(".attribution-chart-row")).toHaveCount(3);
  await page.getByRole("button", { name: "Закрыть", exact: true }).click();
  await page.getByLabel("Папка проекта").fill(path);
  const reopened = page.waitForResponse((item) => item.url().endsWith("/api/projects/open") && item.request().method() === "POST");
  await page.getByRole("button", { name: "Открыть проект", exact: true }).click();
  const sessionId = (await (await reopened).json()).session_id;
  const dataset = await page.request.get(`http://127.0.0.1:8010/api/projects/${sessionId}/dataset`);
  const restored = await dataset.json();
  expect(restored.contract).toEqual(frozenContract);
  expect(restored.profile.row_count).toBe(96);
  await nav(page, "Доказательства").click();
  await expect(page.getByTestId("explanation-attribution-chart").locator(".attribution-chart-row")).toHaveCount(3);
  expect(await readSaved(page, sessionId, `evidence/explanations/${explanation.explanation_id}`)).toEqual(explanation);
  expect((await readSaved(page, sessionId, `training/runs/${run.run_id}`)).model_artifact_sha256).toBe(run.model_artifact_sha256);
  await testInfo.attach("xlsx-reopen-binding.json", { body: JSON.stringify({ run_id: run.run_id, explanation_id: explanation.explanation_id, job_id: generation.job_id, dataset_fingerprint: frozenContract.dataset_fingerprint, reopen_verified: true }, null, 2), contentType: "application/json" });
});

test("a completed practice project can switch to the user's CSV without mixing saved results", async ({ page }, testInfo) => {
  test.setTimeout(120_000);
  const path = join(tmpdir(), `ruflex-practice-to-own-file-${Date.now()}`);
  const initialSessionId = await createProject(page, path, true);
  const post = (route: string) => page.waitForResponse(item => item.url().endsWith(route) && item.request().method() === "POST");
  const savedPost = async (response: ReturnType<Page["waitForResponse"]>) => {
    const value = await response;
    expect(value.status(), await value.text()).toBe(201);
    return value.json();
  };
  await page.getByLabel(label("Training model", "Модель для обучения")).selectOption("decision_tree");
  const initialFit = post("/api/projects/training/run");
  await page.locator('[data-ruflex-action="training.run"]').click();
  const practiceRun = await savedPost(initialFit);
  await page.getByRole("button", { name: label("Open analysis", "Перейти к анализу"), exact: true }).click();
  const practiceEvaluationResponse = post("/api/projects/analyses/evaluations");
  await page.locator('[data-ruflex-action="evaluation.save"]').click();
  const practiceEvaluation = await savedPost(practiceEvaluationResponse);
  const practiceThresholdResponse = post("/api/projects/analyses/thresholds");
  await page.locator('[data-ruflex-action="threshold.select"]').click();
  const practiceThreshold = await savedPost(practiceThresholdResponse);
  await page.locator(".final-test-confirm input").check();
  const practiceFinalResponse = post("/api/projects/analyses/final-test");
  await page.locator('[data-ruflex-action="final_test.execute"]').click();
  const practiceFinal = await savedPost(practiceFinalResponse);
  expect(practiceEvaluation.run_id).toBe(practiceRun.run_id);
  expect(practiceThreshold.run_id).toBe(practiceRun.run_id);
  expect(practiceThreshold.evaluation_id).toBe(practiceEvaluation.evaluation_id);
  expect(practiceFinal.run_id).toBe(practiceRun.run_id);
  expect(practiceFinal.dataset_fingerprint).toBe(practiceRun.dataset_fingerprint);
  expect(practiceFinal.evaluation_id).toBe(practiceEvaluation.evaluation_id);
  expect(practiceFinal.threshold_id).toBe(practiceThreshold.threshold_id);
  const ownContract = await importUserCsv(page, "regression");
  expect(ownContract.dataset_fingerprint).not.toBe(practiceRun.dataset_fingerprint);
  await nav(page, "Обучение").click();
  await page.getByLabel(label("Training model", "Модель для обучения")).selectOption("linear_regression");
  await expect(page.getByText(label("This saved result belongs to a previous dataset. Train a model on the current dataset to continue.", "Этот результат относится к предыдущему набору данных. Обучите модель на текущем наборе, чтобы продолжить."))).toBeVisible();
  await expect(page.getByRole("button", { name: label("Open analysis", "Перейти к анализу"), exact: true })).toBeDisabled();
  const ownFit = post("/api/projects/training/run");
  await page.locator('[data-ruflex-action="training.run"]').click();
  const ownRun = await savedPost(ownFit);
  expect(ownRun.dataset_fingerprint).toBe(ownContract.dataset_fingerprint);
  expect(ownRun.task).toBe("regression");
  expect(ownRun.feature_columns).toEqual(ownContract.feature_columns);
  await expect(page.getByTestId("trained-model-name")).toBeVisible();
  const history = page.getByTestId("previous-analysis-history");
  const previousIds = [practiceEvaluation.evaluation_id, practiceThreshold.threshold_id, practiceFinal.final_test_id];
  async function showHistory(checkCollapsed = false) {
    const showTree = page.getByRole("button", { name: label("Show project explorer", "Показать дерево проекта"), exact: true });
    if (await showTree.isVisible()) await showTree.click();
    await expect(history).toBeVisible();
    if (checkCollapsed) await expect(history).not.toHaveAttribute("open", "");
    if (await history.getAttribute("open") === null) await history.locator("summary").click();
    for (const id of previousIds) {
      const record = history.locator(`[data-analysis-id="${id}"]`);
      await expect(record).toBeVisible();
      await expect(record).toHaveAttribute("data-run-id", practiceRun.run_id);
      await expect(record).toHaveAttribute("data-model-kind", practiceRun.model_kind);
      await expect(record).toHaveAttribute("data-dataset-fingerprint", practiceRun.dataset_fingerprint);
      await expect(record).toContainText(practiceRun.run_id.slice(0, 8));
      await expect(record).toContainText(practiceRun.dataset_fingerprint.slice(0, 12));
    }
    await expect(history.locator(`[data-run-id="${ownRun.run_id}"]`)).toHaveCount(0);
    await expect(page.getByRole("button", { name: ru ? /Порог решения.*raw/ : /Decision threshold.*raw/ })).toHaveCount(0);
    await expect(page.getByRole("button", { name: ru ? /Оценка на финальном тесте.*правило зафиксировано/ : /Final-test evaluation.*frozen policy/ })).toHaveCount(0);
  }
  await showHistory(true);
  await capture(page, testInfo, "practice-to-own-csv");
  // The old final-test record must not become the active evaluation of the new dataset.
  await page.getByRole("button", { name: label("Open analysis", "Перейти к анализу"), exact: true }).click();
  const ownEvaluationResponse = post("/api/projects/analyses/evaluations");
  await page.locator('[data-ruflex-action="evaluation.save"]').click();
  const ownEvaluation = await savedPost(ownEvaluationResponse);
  expect(ownEvaluation.run_id).toBe(ownRun.run_id);
  expect(ownEvaluation.dataset_fingerprint).toBe(ownContract.dataset_fingerprint);
  await expect(page.getByRole("heading", { name: label("Final test remains closed", "Финальный тест закрыт"), exact: true })).toBeVisible();
  await expect(page.locator('[data-ruflex-action="threshold.select"]')).toHaveCount(0);
  await showHistory();
  await page.locator(".final-test-confirm input").check();
  const ownFinalResponse = post("/api/projects/analyses/final-test");
  await page.locator('[data-ruflex-action="final_test.execute"]').click();
  const ownFinal = await savedPost(ownFinalResponse);
  expect(ownFinal.run_id).toBe(ownRun.run_id);
  expect(ownFinal.evaluation_id).toBe(ownEvaluation.evaluation_id);
  expect(ownFinal.dataset_fingerprint).toBe(ownContract.dataset_fingerprint);
  expect(ownFinal.threshold_id).toBeNull();
  // History survives replacement of every active analysis pointer.
  // After the new final result, the current final-test button is expected, so
  // restrict history assertions to exact old rows and their immutable identities.
  async function checkPersistedHistory(sessionId: string) {
    expect(await readSaved(page, sessionId, `analyses/evaluations/${practiceEvaluation.evaluation_id}`)).toEqual(practiceEvaluation);
    expect(await readSaved(page, sessionId, `analyses/thresholds/${practiceThreshold.threshold_id}`)).toEqual(practiceThreshold);
    expect(await readSaved(page, sessionId, `analyses/final-test/${practiceFinal.final_test_id}`)).toEqual(practiceFinal);
    expect(await readSaved(page, sessionId, `analyses/evaluations/${ownEvaluation.evaluation_id}`)).toEqual(ownEvaluation);
    expect(await readSaved(page, sessionId, `analyses/final-test/${ownFinal.final_test_id}`)).toEqual(ownFinal);
    expect((await readSaved(page, sessionId, `training/runs/${practiceRun.run_id}`)).model_artifact_sha256).toBe(practiceRun.model_artifact_sha256);
    expect((await readSaved(page, sessionId, `training/runs/${ownRun.run_id}`)).model_artifact_sha256).toBe(ownRun.model_artifact_sha256);
    expect(await readSaved(page, sessionId, "analyses/final-test/latest")).toEqual(ownFinal);
    const showTree = page.getByRole("button", { name: label("Show project explorer", "Показать дерево проекта"), exact: true });
    if (await showTree.isVisible()) await showTree.click();
    await expect(history).toBeVisible();
    if (await history.getAttribute("open") === null) await history.locator("summary").click();
    for (const id of previousIds) {
      const row = history.locator(`[data-analysis-id="${id}"]`);
      await expect(row).toBeVisible();
      await expect(row).toHaveAttribute("data-run-id", practiceRun.run_id);
      await expect(row).toHaveAttribute("data-model-kind", practiceRun.model_kind);
      await expect(row).toHaveAttribute("data-dataset-fingerprint", practiceRun.dataset_fingerprint);
    }
    await expect(history.locator(`[data-analysis-id="${ownFinal.final_test_id}"]`)).toHaveCount(0);
    await expect(page.getByRole("heading", { name: label("Final-test evidence persisted separately", "Результат финального теста сохранён отдельно") })).toBeVisible();
    await expect(page.locator(".final-test-gate .comparison-protocol-line").getByText(ownFinal.final_test_id.slice(0, 12), { exact: false })).toBeVisible();
  }
  await checkPersistedHistory(initialSessionId);
  await page.getByRole("button", { name: label("Close", "Закрыть"), exact: true }).click();
  await page.getByLabel(label("Project path", "Папка проекта")).fill(path);
  const opened = post("/api/projects/open");
  await page.getByRole("button", { name: label("Open project", "Открыть проект"), exact: true }).click();
  const openedResponse = await opened;
  expect(openedResponse.ok()).toBe(true);
  const sessionId = (await openedResponse.json()).session_id;
  expect((await readSaved(page, sessionId, "dataset")).contract).toEqual(ownContract);
  await nav(page, "Анализ").click();
  await checkPersistedHistory(sessionId);
  await capture(page, testInfo, "practice-history-after-reopen");
  await testInfo.attach("persisted-analysis-history.json", { body: JSON.stringify({ practice: { run: practiceRun.run_id, dataset: practiceRun.dataset_fingerprint, model: practiceRun.model_kind, evaluation: practiceEvaluation.evaluation_id, threshold: practiceThreshold.threshold_id, final: practiceFinal.final_test_id }, own: { run: ownRun.run_id, dataset: ownRun.dataset_fingerprint, model: ownRun.model_kind, evaluation: ownEvaluation.evaluation_id, final: ownFinal.final_test_id }, reopen_verified: true, language: ru ? "ru" : "en" }, null, 2), contentType: "application/json" });
});
