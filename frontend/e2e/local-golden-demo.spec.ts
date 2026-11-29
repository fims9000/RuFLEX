import { expect, test } from "@playwright/test";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

test("one equipment project preserves the complete local demonstration evidence chain", async ({ page }, testInfo) => {
  test.skip(process.env.VITE_RUFLEX_UI_LANG !== "ru", "Russian demonstration route");
  test.setTimeout(180_000);
  const output = process.env.RUFLEX_DEMO_OUTPUT
    ? resolve(process.env.RUFLEX_DEMO_OUTPUT)
    : testInfo.outputPath("demonstration");
  const root = join(output, "project");
  expect(existsSync(output), "The demo builder requires a new output folder to preserve existing files").toBeFalsy();
  mkdirSync(dirname(output), { recursive: true });
  mkdirSync(output);
  const api = "http://127.0.0.1:8010/api";
  const records: Array<{ endpoint: string; result: unknown }> = [];
  let session: string;
  const post = async (endpoint: string, data: Record<string, unknown> = {}) => {
    const response = await page.request.post(`${api}/projects/${endpoint}`, { data: { session_id: session, ...data }, timeout: 60_000 });
    expect(response.ok(), `${endpoint}: ${await response.text()}`).toBeTruthy();
    const result = await response.json();
    records.push({ endpoint, result });
    return result;
  };
  const nav = (name: string) => page.getByRole("navigation", { name: "Разделы Studio" }).getByRole("button", { name, exact: true });
  const capture = async (name: string) => page.screenshot({ path: join(output, name), fullPage: true, animations: "disabled" });

  // Use the existing telemetry teaching template, including its declared row IDs.
  await page.goto("/");
  await page.setViewportSize({ width: 1440, height: 960 });
  await page.getByLabel("Папка проекта").fill(root);
  await page.getByLabel("Название проекта").fill("Оборудование · полный учебный сценарий");
  await page.getByLabel("Тип нового проекта").selectOption("practice");
  const createdResponse = page.waitForResponse(response => response.url().endsWith("/api/projects") && response.request().method() === "POST");
  const confirmedResponse = page.waitForResponse(response => response.url().endsWith("/dataset/confirm") && response.request().method() === "POST");
  await page.getByRole("button", { name: "Создать проект", exact: true }).click();
  const created = await (await createdResponse).json();
  session = created.session_id;
  const confirmedHttp = await confirmedResponse;
  const confirmed = await confirmedHttp.json();
  expect(confirmed.contract.feature_columns).toHaveLength(2);
  writeFileSync(join(output, "equipment-synthetic.csv"), confirmedHttp.request().postDataJSON().csv_text, "utf8");
  await expect(page.getByLabel("Модель для обучения")).toBeVisible();
  await capture("01-data-and-model-choice.png");

  const scope = await post("generalization/contracts", {
    intended_use: "Учебный разбор синтетической телеметрии оборудования с ручной проверкой решений.",
    novelty_axes: [{ axis: "entity", expected_future_relation: "Only existing synthetic teaching entities are demonstrated", evaluation_requirement: "Independent entity-holdout validation is required before an unseen-entity claim" }],
    supported_scope: [{ field: "temperature", operator: "in", value: Array.from({ length: 20 }, (_, i) => i + 10), rationale: "Temperature values of the existing synthetic fixture" }],
    forbidden_scope: [], unsupported_action: "REVIEW",
  });
  await post(`generalization/contracts/${scope.contract.contract_id}/freeze`);

  const fis = await post("fis/default", { name: "Учебные правила оборудования" });
  fis.system_type = "sugeno";
  for (const [index, rule] of fis.rules.entries()) {
    rule.sugeno_consequent = { kind: "constant", constant: [0.1, 0.5, 0.9][index % 3], coefficients: {}, intercept: 0 };
  }
  const savedFis = await post("fis/save", { spec: fis });
  const fisSample = Object.fromEntries(savedFis.inputs.map((variable: { name: string; minimum: number; maximum: number }) => [variable.name, (variable.minimum + variable.maximum) / 2]));
  const requirement = { fis_id: savedFis.fis_id, name: "Конечный выход учебной FIS", kind: "output_range", sample: fisSample, minimum: -100, maximum: 100, rationale: "Teaching smoke requirement, not a field safety bound" };
  const sourceRequirement = await post("evidence/behavior-specs", requirement);
  const sourceResult = await post("evidence/behavior-specs/run", { spec_id: sourceRequirement.spec_id });
  const correction = await post("fis/expert-correction", { locked_rule_ids: [savedFis.rules[0].rule_id], seed: 42 });
  expect(correction.correction.test_status).toBe("LOCKED_NOT_EVALUATED");
  expect(correction.fis.rules[0].sugeno_consequent.constant).toBe(savedFis.rules[0].sugeno_consequent.constant);
  const trace = await post("fis/evaluate", { inputs: fisSample, persist_trace: true });
  expect(trace.evaluation.trace.reconstruction_error).toBeLessThanOrEqual(1e-12);
  const fisRequirement = await post("evidence/behavior-specs", requirement);
  const correctedResult = await post("evidence/behavior-specs/run", { spec_id: fisRequirement.spec_id });
  await post("evidence/behavior-specs/compare", { baseline_result_id: sourceResult.result_id, candidate_result_id: correctedResult.result_id });

  const training = { seed: 42, split_seed: 42, max_epochs: 4, max_rules: 4, patience: 2, validation_fraction: 0.2, test_fraction: 0.2 };
  const anfis = await post("training/run", { ...training, model_kind: "flat_neuro_fuzzy" });
  const tree = await post("training/run", { ...training, model_kind: "decision_tree", max_depth: 4 });
  const baseline = await post("training/run", { ...training, model_kind: "logistic_regression" });
  const study = await post("training/studies", { ...training, name: "Три обучения на одном разбиении", model_kind: "random_forest", n_estimators: 8, seeds: [11, 13, 17], randomness_protocol: "TRAINING_VARIABILITY", selection_metric: "f1" });
  expect(new Set(study.seed_runs.map((run: { split_seed: number }) => run.split_seed))).toEqual(new Set([42]));
  const evaluation = await post("analyses/evaluations", { run_id: study.selected_run_id });
  const calibration = await post("analyses/calibrations", { evaluation_id: evaluation.evaluation_id });
  // The Stability Gate uses an explicitly raw validation-derived threshold.
  const threshold = await post("analyses/thresholds", { evaluation_id: evaluation.evaluation_id, calibration_id: null, objective: "f1" });
  const selective = await post("analyses/selective-policies", { evaluation_id: evaluation.evaluation_id, threshold_id: threshold.threshold_id, confidence_cutoff: 0.8 });
  const stability = await post("analyses/stability", { study_id: study.study_id, evaluation_id: evaluation.evaluation_id, threshold_id: threshold.threshold_id });
  expect(stability.validation_alignment_status).toBe("EXACT_MATCH");
  const gate = await post("analyses/stability-policies", { analysis_id: stability.analysis_id, evaluation_id: evaluation.evaluation_id, min_confidence: 0.9, min_class_agreement: 0.8, max_probability_std: 0.15 });
  await post("analyses/comparisons", { run_ids: [tree.run_id, baseline.run_id, anfis.run_id, study.selected_run_id], include_active_fis: true });
  await post("analyses/slices", { evaluation_id: evaluation.evaluation_id, metric: "f1", definitions: [{ name: "Один валидационный пример", kind: "manual", source_rows: [evaluation.prediction_preview[0].source_row] }] });

  const sample = { ...fisSample };
  const explanationIds: string[] = [];
  for (const runId of [tree.run_id, study.selected_run_id]) {
    for (const temperature of [20, 21]) {
      const explanation = await post("evidence/explanations", { run_id: runId, sample: { ...sample, temperature }, method: "occlusion" });
      explanationIds.push(explanation.explanation_id);
      const check = await post("evidence/explanation-checks", { explanation_id: explanation.explanation_id });
      expect(["PASSED_AVAILABLE_CHECKS", "WARNING"]).toContain(check.status);
    }
  }
  await post("evidence/explanation-reproducibility", { explanation_ids: explanationIds });
  const behavior = await post("evidence/behavior-specs", { run_id: study.selected_run_id, name: "Вероятность в диапазоне 0–1", kind: "output_range", sample, minimum: 0, maximum: 1, rationale: "Probability schema check on one declared synthetic input" });
  await post("evidence/behavior-specs/run", { spec_id: behavior.spec_id });
  await post("training/tree-path", { run_id: tree.run_id, sample });
  await post("evidence/exhaustive-lab", { kind: "decision_tree_structure", run_id: tree.run_id });
  const monitoring = await post("evidence/condition-monitoring-demo", { telemetry: { ...sample, temperature: 20 }, metadata: { temperature: 20 }, policy_id: selective.policy_id, generalization_contract_id: scope.contract.contract_id });
  expect(["ACCEPT", "REVIEW", "OUT_OF_SCOPE"]).toContain(monitoring.decision);

  // All fitting, expert corrections and policy choices above precede final-test access.
  const finalTest = await post("analyses/final-test", { evaluation_id: evaluation.evaluation_id, threshold_id: threshold.threshold_id, stability_gate_policy_id: gate.policy_id });
  expect(finalTest.status).toBe("FINAL_TEST_EVALUATED");
  const assurance = await post("evidence/assurance-cases");
  expect(assurance.gates.find((item: { key: string }) => item.key === "project_integrity").status).toBe("PASS");
  const bundle = await post("evidence/verification-bundles");
  const validation = await page.request.post(`${api}/verification-bundles/validate`, { data: { path: bundle.path } });
  expect((await validation.json()).status).toBe("PASS");
  const downloaded = await page.request.get(`${api}/projects/${session}/evidence/verification-bundles/${bundle.bundle_id}/download`);
  expect(downloaded.ok()).toBeTruthy();
  const bundleBytes = await downloaded.body();
  expect(createHash("sha256").update(bundleBytes).digest("hex")).toBe(bundle.sha256);
  writeFileSync(join(output, "verification-bundle.zip"), bundleBytes);
  const beforeReopen = await page.request.get(`${api}/projects/${session}/integrity`);
  expect(beforeReopen.ok()).toBeTruthy();
  expect((await beforeReopen.json()).status).toBe("PASS");
  await page.getByRole("button", { name: "Закрыть", exact: true }).click();
  await page.getByLabel("Папка проекта").fill(root);
  const reopenedResponse = page.waitForResponse(response => response.url().endsWith("/api/projects/open") && response.request().method() === "POST");
  await page.getByRole("button", { name: "Открыть проект", exact: true }).click();
  const reopened = await (await reopenedResponse).json();
  session = reopened.session_id;
  expect(reopened.project_id).toBe(created.project_id);
  const integrity = await page.request.get(`${api}/projects/${session}/integrity`);
  expect((await integrity.json()).status).toBe("PASS");
  const savedFinal = await page.request.get(`${api}/projects/${session}/analyses/final-test/latest`);
  expect((await savedFinal.json()).final_test_id).toBe(finalTest.final_test_id);
  for (const [section, screenshot] of [["Модели", "02-fuzzy-model.png"], ["Обучение", "03-training-and-stability.png"], ["Анализ", "04-final-test.png"], ["Доказательства", "05-evidence.png"]]) {
    if (section === "Анализ") {
      await nav("Проект").click();
      await page.getByTestId("lineage-object-list").locator(`[data-lineage-object-id="${finalTest.final_test_id}"]`).click();
      const result = page.getByRole("heading", { name: "Результат финального теста сохранён отдельно" });
      await expect(result).toBeVisible();
      await result.scrollIntoViewIfNeeded();
    } else {
      await nav(section).click();
    }
    await expect(page.getByRole("alert")).toHaveCount(0);
    await capture(screenshot);
  }
  await page.getByLabel("Сменить тему").click();
  await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme", "dark");
  await capture("06-evidence-dark.png");
  const receipt = {
    project_id: created.project_id,
    synthetic: true,
    dataset: "practice-telemetry",
    rows: 80,
    features: 2,
    study_id: study.study_id,
    selected_run_id: study.selected_run_id,
    final_test_id: finalTest.final_test_id,
    bundle_sha256: bundle.sha256,
    integrity: "PASS",
    calibration_evidence_id: calibration.calibration_id,
    policy_probability_source: "raw",
    records,
  };
  writeFileSync(join(output, "demo-receipt.json"), JSON.stringify(receipt, null, 2), "utf8");
  await page.getByRole("button", { name: "Закрыть", exact: true }).click();
});
