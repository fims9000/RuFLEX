import { setPanel } from "./helpers/workspacePanels";
import { expect, test } from "@playwright/test";
import { openTrainingSettings } from "./helpers/trainingSettings";
import { mkdir, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const productScreenshots = resolve(import.meta.dirname, "../../docs/product/screenshots");
const productRuntimeEvidence = resolve(import.meta.dirname, "../../docs/product/PRODUCT_V1_EVIDENCE_RUNTIME.json");
const updateProductEvidence = process.env.RUFLEX_UPDATE_PRODUCT_EVIDENCE === "1";

function projectPath(): string {
  return join(tmpdir(), `ruflex-product-evidence-${Date.now()}-${Math.random().toString(16).slice(2)}`);
}

function telemetryCsv(): string {
  const rows = ["device_id,temperature,torque,target"];
  for (let index = 0; index < 80; index += 1) {
    const temperature = 8 + index * 0.55;
    const torque = 12 + (index * 13) % 75;
    rows.push(`device-${index % 4},${temperature.toFixed(2)},${torque.toFixed(2)},${temperature + torque > 64 ? 1 : 0}`);
  }
  return `${rows.join("\n")}\n`;
}

async function capture(page: import("@playwright/test").Page, directory: string, filename: string, anchor?: import("@playwright/test").Locator) {
  if (anchor) await anchor.scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(directory, filename) });
}

/**
 * This is not a fixture gallery. It creates one canonical persisted project,
 * drives the React Studio. Product-doc screenshots are replaced only in the
 * explicit capture mode; ordinary E2E runs write their proof to test output.
 */
test("PRODUCT-EVIDENCE captures the frozen V1 Studio route from persisted objects", async ({ page }, testInfo) => {
  test.setTimeout(180_000);
  page.setDefaultTimeout(15_000);
  const screenshots = updateProductEvidence ? productScreenshots : testInfo.outputPath("product-evidence");
  const runtimeEvidence = updateProductEvidence ? productRuntimeEvidence : join(screenshots, "PRODUCT_V1_EVIDENCE_RUNTIME.json");
  await mkdir(screenshots, { recursive: true });
  const path = projectPath();
  const ids: Record<string, unknown> = { project_path: "ephemeral local product-evidence project", object_types: [] };

  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.getByLabel("Project path").fill(path);
  await page.getByLabel("Project name").fill("Product V1 evidence demonstration");
  await page.getByRole("button", { name: "Create project", exact: true }).click();
  await page.getByRole("button", { name: "Show project explorer", exact: true }).click();
  await expect(page.locator(".project-object-tree")).toBeVisible();

  await page.getByRole("navigation", { name: "Workbench navigation" }).getByTitle("DATA").click();
  await page.getByLabel("CSV data").fill(telemetryCsv());
  await page.getByRole("button", { name: "Inspect dataset", exact: true }).click();
  await expect(page.getByText(/Rows: 80 · columns: 4/)).toBeVisible({ timeout: 30_000 });
  await page.getByRole("button", { name: "Confirm dataset contract", exact: true }).click();
  await expect(page.getByText(/Contract: target · binary_classification/)).toBeVisible();
  await capture(page, screenshots, "01_project_explorer.png");
  await capture(page, screenshots, "02_dataset_contract.png", page.getByText(/Contract: target · binary_classification/));

  // Declare scope before any test access. It remains an operational declaration,
  // not evidence of generalization outside the stated support.
  await page.getByLabel("Intended use").fill("Equipment health decision support with human review");
  await page.getByLabel("Novelty axis").selectOption("device");
  await page.getByLabel("Generalization scope field").selectOption("temperature");
  await page.getByLabel("Supported values").fill("10, 20, 30");
  await page.getByLabel("Forbidden values").fill("999");
  await page.getByLabel("Candidate value to classify").fill("999");
  await page.getByRole("button", { name: "Declare generalization contract", exact: true }).click();
  await page.getByRole("button", { name: "Freeze evaluation contract", exact: true }).click();
  await page.getByRole("button", { name: "Check candidate scope", exact: true }).click();
  await expect(page.getByText(/Outside supported scope: BLOCK/)).toBeVisible();

  await page.getByRole("button", { name: "New FIS from dataset" }).click();
  await page.getByRole("button", { name: "Create FIS from dataset", exact: true }).click();
  await expect(page.locator(".fis-workspace")).toBeVisible();
  await expect(page.getByLabel("FIS family")).toBeVisible();
  await expect(page.locator(".fis-workspace").getByText(/· executable model/)).toBeVisible();
  await capture(page, screenshots, "03_fis_designer.png");
  await page.getByLabel("FIS family").selectOption("sugeno");
  await page.getByRole("button", { name: "Save FIS", exact: true }).click();
  let fisEvaluationPostCount = 0;
  await page.route("**/api/projects/fis/evaluate", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    fisEvaluationPostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "FIS trace response lost after persistence" }) });
  });
  await page.getByRole("button", { name: "Run exact inference", exact: true }).click();
  await expect(page.getByTestId("fis-evaluation-recovery")).toContainText("FIS trace response lost after persistence");
  await page.getByRole("button", { name: "Retry exact FIS trace lookup", exact: true }).click();
  await expect(page.getByTestId("fis-evaluation-recovery")).toHaveCount(0);
  expect(fisEvaluationPostCount).toBe(1);
  await expect(page.getByText("OUTPUT", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Open exact trace", exact: true }).click();
  await expect(page.getByText("E4 · EXACT COMPUTATIONAL TRACE", { exact: true })).toBeVisible();
  await capture(page, screenshots, "04_exact_fis_trace.png");

  await page.getByRole("button", { name: "S", exact: true }).click();
  await page.getByLabel("Training model").selectOption("logistic_regression");
  await page.getByRole("button", { name: "Run real training", exact: true }).click();
  await expect(page.locator(".run-provenance")).toContainText("model artifact persisted", { timeout: 30_000 });
  await openTrainingSettings(page);
  await page.getByLabel("Study seeds").fill("7, 8, 9");
  await page.getByRole("button", { name: "Run multi-seed study", exact: true }).click();
  await expect(page.getByText("Validation f1 across seeds", { exact: true })).toBeVisible({ timeout: 45_000 });
  await capture(page, screenshots, "05_training_and_study.png", page.getByText("Validation f1 across seeds", { exact: true }));
  await page.getByRole("button", { name: "A", exact: true }).click();
  let studyComparisonPostCount = 0;
  await page.route("**/api/projects/analyses/comparisons", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    studyComparisonPostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Validation comparison response lost after persistence" }) });
  });
  await page.getByRole("button", { name: "Compare study seeds", exact: true }).click();
  await expect(page.getByTestId("comparison-recovery")).toContainText("Validation comparison response lost after persistence");
  await page.getByRole("button", { name: "Retry exact comparison lookup", exact: true }).click();
  await expect(page.getByTestId("comparison-recovery")).toHaveCount(0);
  expect(studyComparisonPostCount).toBe(1);
  await expect(page.getByText("SAVED MODEL COMPARISON · VALIDATION ONLY", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "S", exact: true }).click();

  // Restore a real logistic run as active evidence subject after the Study.
  await page.getByRole("button", { name: "S", exact: true }).click();
  await page.getByLabel("Training model").selectOption("logistic_regression");
  await page.getByRole("button", { name: "Run real training", exact: true }).click();
  await expect(page.locator(".run-provenance")).toContainText("model artifact persisted", { timeout: 30_000 });
  await page.getByRole("button", { name: "A", exact: true }).click();
  let evaluationPostCount = 0;
  await page.route("**/api/projects/analyses/evaluations", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    evaluationPostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Validation Evaluation response lost after persistence" }) });
  });
  await page.getByRole("button", { name: "Save validation evidence", exact: true }).click();
  await expect(page.getByTestId("evaluation-recovery")).toContainText("Validation Evaluation response lost after persistence");
  await page.getByRole("button", { name: "Retry saved Evaluation lookup", exact: true }).click();
  await expect(page.getByTestId("evaluation-recovery")).toHaveCount(0);
  expect(evaluationPostCount).toBe(1);
  const calibrationButton = page.getByRole("button", { name: "Fit validation calibration", exact: true });
  let calibrationPostCount = 0;
  await page.route("**/api/projects/analyses/calibrations", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    calibrationPostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Calibration response lost after persistence" }) });
  });
  await calibrationButton.click();
  await expect(page.getByTestId("validation-policy-recovery")).toContainText("Calibration response lost after persistence");
  await expect(page.getByRole("button", { name: "Evaluate frozen final test", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry exact saved policy lookup", exact: true }).click();
  await expect(page.getByTestId("validation-policy-recovery")).toHaveCount(0);
  expect(calibrationPostCount).toBe(1);
  await expect(page.getByRole("button", { name: "Refit calibration", exact: true })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Brier calibrated", { exact: true })).toBeVisible();
  await capture(page, screenshots, "06_evaluation_and_calibration.png", page.getByText("Brier calibrated", { exact: true }));
  let thresholdPostCount = 0;
  await page.route("**/api/projects/analyses/thresholds", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    thresholdPostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Threshold response lost after persistence" }) });
  });
  await page.getByRole("button", { name: "Select F1 threshold (calibrated)", exact: true }).click();
  await expect(page.getByTestId("validation-policy-recovery")).toContainText("Threshold response lost after persistence");
  await page.getByRole("button", { name: "Retry exact saved policy lookup", exact: true }).click();
  await expect(page.getByTestId("validation-policy-recovery")).toHaveCount(0);
  expect(thresholdPostCount).toBe(1);
  await expect(page.getByRole("heading", { name: "Probability → calibration → threshold → class", exact: true })).toBeVisible();
  await capture(page, screenshots, "07_decision_threshold.png", page.getByRole("heading", { name: "Probability → calibration → threshold → class", exact: true }));
  await page.getByLabel("Selective confidence cutoff").fill("0.80");
  let selectivePostCount = 0;
  await page.route("**/api/projects/analyses/selective-policies", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    selectivePostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Selective policy response lost after persistence" }) });
  });
  await page.getByRole("button", { name: "Save ACCEPT / REVIEW policy", exact: true }).click();
  await expect(page.getByTestId("validation-policy-recovery")).toContainText("Selective policy response lost after persistence");
  await page.getByRole("button", { name: "Retry exact saved policy lookup", exact: true }).click();
  await expect(page.getByTestId("validation-policy-recovery")).toHaveCount(0);
  expect(selectivePostCount).toBe(1);
  await expect(page.getByText("REVIEW BELOW 0.80", { exact: false })).toBeVisible();
  await capture(page, screenshots, "12_selective_review_policy.png", page.getByText("REVIEW BELOW 0.80", { exact: false }));
  // Final-test access is deferred until every demonstration fit/refit is done.
  // The original route attempted a second fit after opening the holdout.
  async function evaluateFrozenTest() {
  await page.getByText(/I confirm this policy was frozen before final-test access/).click();
  let finalTestPostCount = 0;
  await page.route("**/api/projects/analyses/final-test", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    finalTestPostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "FinalTestEvaluation response lost after access" }) });
  });
  await page.getByRole("button", { name: "Evaluate frozen final test", exact: true }).click();
  await expect(page.getByTestId("final-test-recovery")).toContainText("FinalTestEvaluation response lost after access");
  await expect(page.getByRole("button", { name: "Evaluate frozen final test", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry exact FinalTestEvaluation lookup", exact: true }).click();
  await expect(page.getByTestId("final-test-recovery")).toHaveCount(0);
  expect(finalTestPostCount).toBe(1);
  await expect(page.getByRole("heading", { name: "Final-test evidence persisted separately", exact: true })).toBeVisible();
  }
  await page.getByLabel("Slice minimum").fill("10");
  await page.getByLabel("Slice maximum").fill("30");
  let slicePostCount = 0;
  await page.route("**/api/projects/analyses/slices", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    slicePostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "SliceAnalysis response lost after persistence" }) });
  });
  await page.getByRole("button", { name: "Run and persist slice", exact: true }).click();
  await expect(page.getByTestId("slice-analysis-recovery")).toContainText("SliceAnalysis response lost after persistence");
  await page.getByRole("button", { name: "Retry saved SliceAnalysis lookup", exact: true }).click();
  await expect(page.getByTestId("slice-analysis-recovery")).toHaveCount(0);
  expect(slicePostCount).toBe(1);
  await expect(page.getByText(/Scope classifications use GeneralizationContract/)).toBeVisible();
  await capture(page, screenshots, "08_generalization_and_slices.png", page.getByText(/Scope classifications use GeneralizationContract/));

  await page.getByRole("button", { name: "E", exact: true }).click();
  await page.getByRole("button", { name: "Generate explanation", exact: true }).click();
  let explanationCheckJobPostCount = 0;
  let loseExplanationCheckOutputRead = true;
  await page.route("**/api/projects/evidence/explanation-check-jobs", async (route) => {
    if (route.request().method() === "POST") explanationCheckJobPostCount += 1;
    await route.continue();
  });
  await page.route("**/api/projects/*/evidence/explanation-checks/*", async (route) => {
    if (route.request().method() === "GET" && loseExplanationCheckOutputRead) {
      loseExplanationCheckOutputRead = false;
      await route.fetch();
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Saved ExplanationCheck response lost after persistence" }) });
      return;
    }
    await route.continue();
  });
  await page.getByRole("button", { name: "Run explanation checks", exact: true }).click();
  await expect(page.getByTestId("explanation-job-resume")).toContainText("Saved ExplanationCheck response lost after persistence");
  await expect(page.getByRole("button", { name: "Run explanation checks", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Recover saved job result", exact: true }).click();
  await expect(page.getByTestId("explanation-check-status")).toHaveAttribute("data-status", "PASSED_AVAILABLE_CHECKS");
  await expect(page.getByTestId("explanation-job-resume")).toHaveCount(0);
  expect(explanationCheckJobPostCount).toBe(1);
  await capture(page, screenshots, "09_xai_and_explanation_check.png", page.getByTestId("explanation-check-status"));
  // Two equivalent declared cases for the first independently trained run.
  await page.getByText("Change the explained input", { exact: true }).click();
  await page.getByLabel("temperature").fill("30");
  await page.getByRole("button", { name: "Generate explanation", exact: true }).click();

  await page.getByRole("button", { name: "S", exact: true }).click();
  await page.getByLabel("Training model").selectOption("decision_tree");
  await page.getByRole("button", { name: "Run real training", exact: true }).click();
  await expect(page.locator(".run-provenance")).toContainText("model artifact persisted", { timeout: 30_000 });
  await page.getByRole("button", { name: "E", exact: true }).click();
  await page.getByRole("button", { name: "Generate explanation", exact: true }).click();
  await page.getByText("Change the explained input", { exact: true }).click();
  await page.getByLabel("temperature").fill("30");
  await page.getByRole("button", { name: "Generate explanation", exact: true }).click();
  const explanationChoices = page.locator('.comparison-choice input[type="checkbox"]');
  await expect(explanationChoices).toHaveCount(4);
  for (let index = 0; index < 4; index += 1) await explanationChoices.nth(index).check();
  let reproducibilityPostCount = 0;
  let loseReproducibilityResponse = true;
  await page.route("**/api/projects/evidence/explanation-reproducibility", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    reproducibilityPostCount += 1;
    if (loseReproducibilityResponse) {
      loseReproducibilityResponse = false;
      await route.fetch();
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Reproducibility response lost after persistence" }) });
      return;
    }
    await route.continue();
  });
  await page.getByRole("button", { name: "Compare explanation reproducibility", exact: true }).click();
  await expect(page.getByTestId("reproducibility-recovery")).toContainText("Reproducibility response lost after persistence");
  await expect(page.getByRole("button", { name: "Compare explanation reproducibility", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry saved comparison lookup", exact: true }).click();
  await expect(page.getByTestId("reproducibility-result")).toContainText("EXPLANATION AGREEMENT");
  await expect(page.getByTestId("reproducibility-recovery")).toHaveCount(0);
  expect(reproducibilityPostCount).toBe(1);
  await capture(page, screenshots, "10_cross_run_reproducibility.png", page.getByTestId("reproducibility-result"));

  let behaviorSpecPostCount = 0;
  await page.route("**/api/projects/evidence/behavior-specs", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    behaviorSpecPostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "BehaviorSpec creation response lost after persistence" }) });
  });
  let behaviorRunPostCount = 0;
  let loseFirstBehaviorResultResponse = true;
  await page.route("**/api/projects/evidence/behavior-specs/run", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    behaviorRunPostCount += 1;
    if (loseFirstBehaviorResultResponse) {
      loseFirstBehaviorResultResponse = false;
      await route.fetch();
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "BehaviorSpec result response lost after persistence" }) });
      return;
    }
    await route.continue();
  });
  await page.getByRole("button", { name: "Create and run BehaviorSpec", exact: true }).click();
  await expect(page.getByTestId("behavior-spec-create-recovery")).toContainText("BehaviorSpec creation response lost after persistence");
  await expect(page.getByRole("button", { name: "Create and run BehaviorSpec", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry saved requirement lookup", exact: true }).click();
  await expect(page.getByTestId("behavior-run-recovery")).toContainText("BehaviorSpec result response lost after persistence");
  await expect(page.getByRole("button", { name: "Create and run BehaviorSpec", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry saved BehaviorSpec", exact: true }).click();
  await expect(page.getByTestId("behavior-result")).toBeVisible();
  await expect(page.getByTestId("behavior-run-recovery")).toHaveCount(0);
  await expect(page.getByTestId("behavior-spec-create-recovery")).toHaveCount(0);
  expect(behaviorSpecPostCount).toBe(1);
  expect(behaviorRunPostCount).toBe(1);
  await capture(page, screenshots, "11_behavior_specs.png", page.getByTestId("behavior-result"));
  let exhaustivePostCount = 0;
  await page.route("**/api/projects/evidence/exhaustive-lab", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    exhaustivePostCount += 1;
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Exhaustive result response lost after persistence" }) });
  });
  await page.getByRole("button", { name: "Enumerate exact Decision Tree paths", exact: true }).click();
  await expect(page.getByTestId("exhaustive-recovery")).toContainText("Exhaustive result response lost after persistence");
  await page.getByRole("button", { name: "Retry saved result lookup", exact: true }).click();
  await expect(page.getByTestId("exhaustive-result")).toContainText("EXACT_FINITE_STRUCTURE");
  await expect(page.getByTestId("exhaustive-recovery")).toHaveCount(0);
  expect(exhaustivePostCount).toBe(1);
  await capture(page, screenshots, "13_exhaustive_lab.png", page.getByTestId("exhaustive-result"));

  // The FIS is a persisted model revision. Open its actual workbench and run
  // the train-only expert correction; no final-test rows are used by this action.
  await setPanel(page, "explorer");
  await page.locator(".project-object-tree").getByRole("button", { name: /Risk FIS.*sugeno/ }).click();
  await expect(page.getByText("EXPERT CORRECTION", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Refit unlocked consequents on TRAIN", exact: true }).click();
  await expect(page.getByText(/Last correction:/)).toBeVisible({ timeout: 20_000 });
  await capture(page, screenshots, "14_expert_correction.png");

  await page.getByRole("button", { name: "E", exact: true }).click();
  let failNextEvidenceOperationStatusRead = true;
  const evidenceOperationStatusUrls: string[] = [];
  await page.route("**/api/projects/*/evidence/explanation-jobs/*", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    evidenceOperationStatusUrls.push(route.request().url());
    if (failNextEvidenceOperationStatusRead) {
      failNextEvidenceOperationStatusRead = false;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary evidence operation status read failure" }) });
      return;
    }
    await route.continue();
  });
  const assuranceJobResponsePromise = page.waitForResponse((response) => response.request().method() === "POST" && response.url().endsWith("/api/projects/evidence/assurance-jobs"));
  await page.getByRole("button", { name: "Build AssuranceCase", exact: true }).click();
  const assuranceJobResponse = await assuranceJobResponsePromise;
  expect(assuranceJobResponse.ok()).toBeTruthy();
  const assuranceJob = await assuranceJobResponse.json() as { job_id: string };
  await expect(page.getByTestId("evidence-operation-resume")).toContainText("Temporary evidence operation status read failure");
  await expect(page.getByRole("button", { name: "Build AssuranceCase", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Export and validate bundle", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Resume saved evidence job", exact: true }).click();
  await expect(page.getByTestId("assurance-case")).toBeVisible();
  await expect(page.getByTestId("evidence-operation-resume")).toHaveCount(0);
  expect(evidenceOperationStatusUrls.every((url) => url.endsWith(`/evidence/explanation-jobs/${assuranceJob.job_id}`))).toBeTruthy();
  await capture(page, screenshots, "16_assurance_case.png", page.getByTestId("assurance-case"));
  failNextEvidenceOperationStatusRead = true;
  const bundleJobResponsePromise = page.waitForResponse((response) => response.request().method() === "POST" && response.url().endsWith("/api/projects/evidence/verification-bundle-jobs"));
  await page.getByRole("button", { name: "Export and validate bundle", exact: true }).click();
  const bundleJobResponse = await bundleJobResponsePromise;
  expect(bundleJobResponse.ok()).toBeTruthy();
  const bundleJob = await bundleJobResponse.json() as { job_id: string };
  await expect(page.getByTestId("evidence-operation-resume")).toContainText("Temporary evidence operation status read failure");
  await page.getByRole("button", { name: "Resume saved evidence job", exact: true }).click();
  await expect(page.getByTestId("verification-bundle")).toBeVisible();
  await expect(page.getByTestId("verification-bundle")).toContainText("Portable validation");
  await expect(page.getByTestId("verification-bundle")).toContainText("PASS");
  await expect(page.getByTestId("evidence-operation-resume")).toHaveCount(0);
  expect(evidenceOperationStatusUrls.every((url) => url.endsWith(`/evidence/explanation-jobs/${assuranceJob.job_id}`) || url.endsWith(`/evidence/explanation-jobs/${bundleJob.job_id}`))).toBeTruthy();
  await capture(page, screenshots, "17_verification_bundle.png", page.getByTestId("verification-bundle"));
  // Restore the original saved policy and its exact model/validation chain,
  // rather than applying it to the subsequently trained decision tree.
  await page.getByRole("button", { name: "P", exact: true }).click();
  await page.locator(".lineage-selective_policy").first().evaluate((node) => node.dispatchEvent(new MouseEvent("click", { bubbles: true })));
  await expect(page.getByText("REVIEW BELOW 0.80", { exact: false })).toBeVisible();
  await evaluateFrozenTest();
  await page.getByRole("button", { name: "E", exact: true }).click();
  let conditionDemoPostCount = 0;
  let conditionDemoRequest: { telemetry: Record<string, number>; policy_id: string; generalization_contract_id: string | null } | null = null;
  let recoveredConditionDemo: { telemetry: Record<string, number>; policy_id: string; generalization_contract_id: string | null; metadata: Record<string, unknown> } | null = null;
  await page.route("**/api/projects/evidence/condition-monitoring-demo", async (route) => {
    if (route.request().method() !== "POST") return route.continue();
    conditionDemoPostCount += 1;
    conditionDemoRequest = route.request().postDataJSON() as { telemetry: Record<string, number>; policy_id: string; generalization_contract_id: string | null };
    await route.fetch();
    await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Condition demo response lost after persistence" }) });
  });
  await page.route("**/api/projects/*/evidence/condition-monitoring-demo/latest", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const response = await route.fetch();
    const body = await response.json() as typeof recoveredConditionDemo;
    recoveredConditionDemo = body;
    await route.fulfill({ response, body: JSON.stringify(body) });
  });
  await page.getByRole("button", { name: "Run telemetry demonstration", exact: true }).click();
  await expect(page.getByTestId("condition-demo-recovery")).toContainText("Condition demo response lost after persistence");
  await page.getByRole("button", { name: "Retry saved demo lookup", exact: true }).click();
  await expect(page.getByTestId("condition-monitoring-demo")).toBeVisible();
  await expect(page.getByTestId("condition-demo-recovery")).toHaveCount(0);
  expect(conditionDemoPostCount).toBe(1);
  expect(recoveredConditionDemo?.policy_id).toBe(conditionDemoRequest?.policy_id);
  expect(recoveredConditionDemo?.telemetry).toEqual(conditionDemoRequest?.telemetry);
  expect(recoveredConditionDemo?.generalization_contract_id).toBe(conditionDemoRequest?.generalization_contract_id);
  expect(recoveredConditionDemo?.metadata).toEqual({});
  await capture(page, screenshots, "18_condition_monitoring_demo.png", page.getByTestId("condition-monitoring-demo"));

  // Add one FIS-bound BehaviorSpec through the real API boundary. The Studio
  // has already created run-bound BehaviorSpecs above; this explicit binding
  // proves the RC2.1 FIS revision lineage edge after the following reopen.
  const lineageSessionResponse = await page.request.post("http://127.0.0.1:8010/api/projects/open", { data: { path } });
  expect(lineageSessionResponse.ok()).toBeTruthy();
  const lineageSession = await lineageSessionResponse.json() as { session_id: string };
  const activeFisResponse = await page.request.get(`http://127.0.0.1:8010/api/projects/${lineageSession.session_id}/fis/active`);
  expect(activeFisResponse.ok()).toBeTruthy();
  const activeFis = await activeFisResponse.json() as { fis_id: string; semantic_hash: string; inputs: Array<{ name: string; minimum: number; maximum: number }> };
  const fisSample = Object.fromEntries(activeFis.inputs.map((input) => [input.name, (input.minimum + input.maximum) / 2]));
  const fisSpecResponse = await page.request.post("http://127.0.0.1:8010/api/projects/evidence/behavior-specs", { data: {
    session_id: lineageSession.session_id, fis_id: activeFis.fis_id, fis_semantic_hash: activeFis.semantic_hash,
    name: "FIS revision range evidence", kind: "output_range", sample: fisSample, comparison_sample: null,
    minimum: 0, maximum: 1, expected_direction: null, tolerance: 1e-9,
    rationale: "Evidence capture: exact FIS revision behavior requirement.",
  } });
  expect(fisSpecResponse.ok()).toBeTruthy();
  const fisSpec = await fisSpecResponse.json() as { spec_id: string };
  const fisResultResponse = await page.request.post("http://127.0.0.1:8010/api/projects/evidence/behavior-specs/run", { data: { session_id: lineageSession.session_id, spec_id: fisSpec.spec_id } });
  expect(fisResultResponse.ok()).toBeTruthy();
  await fisResultResponse.json() as { result_id: string };
  // Persist a real same-requirement comparison across two model artifacts so
  // the reopen check below verifies a saved object, not just an empty list.
  const runBoundSpecsResponse = await page.request.get(`http://127.0.0.1:8010/api/projects/${lineageSession.session_id}/evidence/behavior-specs`);
  expect(runBoundSpecsResponse.ok()).toBeTruthy();
  const runBoundSpecs = await runBoundSpecsResponse.json() as Array<Record<string, unknown>>;
  const runBoundSpec = runBoundSpecs.find((item) => typeof item.run_id === "string");
  expect(runBoundSpec).toBeTruthy();
  const trainingRunsResponse = await page.request.get(`http://127.0.0.1:8010/api/projects/${lineageSession.session_id}/training/runs`);
  expect(trainingRunsResponse.ok()).toBeTruthy();
  const trainingRuns = await trainingRunsResponse.json() as Array<{ run_id: string; feature_columns: string[] }>;
  const alternateRun = trainingRuns.find((item) => item.run_id !== runBoundSpec?.run_id && JSON.stringify(item.feature_columns) === JSON.stringify((runBoundSpec?.sample as Record<string, unknown> | undefined) ? Object.keys(runBoundSpec.sample as Record<string, unknown>) : []));
  expect(alternateRun, "a second persisted run with the same feature order is required for revision comparison").toBeTruthy();
  const { schema_version: _schemaVersion, spec_id: _specId, created_at: _createdAt, run_id: _runId, model_artifact_sha256: _artifactSha, fis_id: _fisId, fis_semantic_hash: _fisHash, ...requirement } = runBoundSpec!;
  const alternateSpecResponse = await page.request.post("http://127.0.0.1:8010/api/projects/evidence/behavior-specs", { data: { session_id: lineageSession.session_id, run_id: alternateRun!.run_id, ...requirement } });
  expect(alternateSpecResponse.ok()).toBeTruthy();
  const alternateSpec = await alternateSpecResponse.json() as { spec_id: string };
  const alternateResultResponse = await page.request.post("http://127.0.0.1:8010/api/projects/evidence/behavior-specs/run", { data: { session_id: lineageSession.session_id, spec_id: alternateSpec.spec_id } });
  expect(alternateResultResponse.ok()).toBeTruthy();
  const alternateResult = await alternateResultResponse.json() as { result_id: string };
  const originalResultsResponse = await page.request.get(`http://127.0.0.1:8010/api/projects/${lineageSession.session_id}/evidence/behavior-specs/results`);
  expect(originalResultsResponse.ok()).toBeTruthy();
  const originalResults = await originalResultsResponse.json() as Array<{ spec_id: string; result_id: string }>;
  const originalResult = originalResults.find((item) => item.spec_id === runBoundSpec!.spec_id);
  expect(originalResult).toBeTruthy();
  const behaviorComparisonResponse = await page.request.post("http://127.0.0.1:8010/api/projects/evidence/behavior-specs/compare", { data: { session_id: lineageSession.session_id, baseline_result_id: originalResult!.result_id, candidate_result_id: alternateResult.result_id } });
  expect(behaviorComparisonResponse.ok()).toBeTruthy();
  const persistedBehaviorComparison = await behaviorComparisonResponse.json() as { transition: string };
  ids.behavior_revision_comparison = "runtime-generated persisted comparison across model artifacts";
  // Runtime IDs are visible in the screenshots as evidence of a real route,
  // but must not make the tracked documentation change on every normal QA run.
  ids.fis_revision = "runtime-generated persisted FIS revision";
  ids.fis_behavior_spec = "runtime-generated persisted BehaviorSpec";
  ids.fis_behavior_result = "runtime-generated persisted BehaviorSpecResult";

  let expertCorrectionReadFailed = false;
  await page.route(`**/api/projects/*/fis/expert-correction/latest`, async (route) => {
    if (!expertCorrectionReadFailed) {
      expertCorrectionReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary expert correction read failure" }) });
      return;
    }
    await route.continue();
  });
  let generalizationReadFailed = false;
  await page.route(`**/api/projects/*/generalization/contracts/active`, async (route) => {
    if (!generalizationReadFailed) {
      generalizationReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary GeneralizationContract read failure" }) });
      return;
    }
    await route.continue();
  });
  let conditionDemoReadFailed = false;
  await page.route(`**/api/projects/*/evidence/condition-monitoring-demo/latest`, async (route) => {
    if (!conditionDemoReadFailed) {
      conditionDemoReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary condition-monitoring evidence read failure" }) });
      return;
    }
    await route.continue();
  });
  let behaviorComparisonReadFailed = false;
  await page.route(`**/api/projects/*/evidence/behavior-specs/comparisons`, async (route) => {
    if (!behaviorComparisonReadFailed) {
      behaviorComparisonReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary BehaviorRevisionComparison read failure" }) });
      return;
    }
    await route.continue();
  });
  let explanationJobsReadFailed = false;
  await page.route(`**/api/projects/*/evidence/explanation-jobs`, async (route) => {
    if (!explanationJobsReadFailed) {
      explanationJobsReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary ExplanationJob read failure" }) });
      return;
    }
    await route.continue();
  });
  let behaviorResultsReadFailed = false;
  await page.route(`**/api/projects/*/evidence/behavior-specs/results`, async (route) => {
    if (!behaviorResultsReadFailed) {
      behaviorResultsReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary BehaviorSpec results read failure" }) });
      return;
    }
    await route.continue();
  });
  let persistedExplanationsReadFailed = false;
  await page.route(`**/api/projects/*/evidence/explanations`, async (route) => {
    if (!persistedExplanationsReadFailed) {
      persistedExplanationsReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary saved explanations read failure" }) });
      return;
    }
    await route.continue();
  });
  let runCapabilitiesReadFailed = false;
  await page.route(`**/api/projects/*/training/runs/*/capabilities`, async (route) => {
    if (!runCapabilitiesReadFailed) {
      runCapabilitiesReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary run capability read failure" }) });
      return;
    }
    await route.continue();
  });
  let runtimeBackendsReadFailed = false;
  await page.route("**/api/runtime/backends", async (route) => {
    if (!runtimeBackendsReadFailed) {
      runtimeBackendsReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary runtime backend catalog failure" }) });
      return;
    }
    await route.continue();
  });
  let comparisonReadFailed = false;
  await page.route(`**/api/projects/*/analyses/comparisons/latest`, async (route) => {
    if (!comparisonReadFailed) {
      comparisonReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary validation comparison read failure" }) });
      return;
    }
    await route.continue();
  });
  let sliceReadFailed = false;
  await page.route(`**/api/projects/*/analyses/slices/latest`, async (route) => {
    if (!sliceReadFailed) {
      sliceReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary SliceAnalysis read failure" }) });
      return;
    }
    await route.continue();
  });
  let latestAssuranceReadFailed = false;
  await page.route(`**/api/projects/*/evidence/assurance-cases/latest`, async (route) => {
    if (!latestAssuranceReadFailed) {
      latestAssuranceReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary AssuranceCase read failure" }) });
      return;
    }
    await route.continue();
  });
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByLabel("Project path").fill(path);
  await page.getByRole("button", { name: "Open project", exact: true }).click();
  await expect(page.getByTestId("evidence-generalization-hydration-error")).toContainText("Temporary GeneralizationContract read failure");
  await expect(page.getByTestId("condition-demo-hydration-error")).toContainText("Temporary condition-monitoring evidence read failure");
  await expect(page.getByRole("button", { name: "Run telemetry demonstration", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry GeneralizationContract", exact: true }).click();
  await expect(page.getByTestId("evidence-generalization-hydration-error")).toHaveCount(0);
  await page.getByRole("button", { name: "Retry condition-monitoring evidence", exact: true }).click();
  await expect(page.getByTestId("condition-demo-hydration-error")).toHaveCount(0);
  await expect(page.getByTestId("condition-monitoring-demo")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run telemetry demonstration", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "E", exact: true }).click();
  await expect(page.getByTestId("runtime-catalog-error")).toContainText("Temporary runtime backend catalog failure");
  await expect(page.getByLabel("Evidence execution backend")).toBeDisabled();
  await expect(page.getByRole("button", { name: "Generate explanation", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry runtime catalogs", exact: true }).click();
  await expect(page.getByTestId("runtime-catalog-error")).toHaveCount(0);
  await expect(page.getByLabel("Evidence execution backend")).toBeEnabled();
  await expect(page.getByTestId("run-capability-error")).toContainText("Temporary run capability read failure");
  await expect(page.getByRole("button", { name: "Generate explanation", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry run capabilities", exact: true }).click();
  await expect(page.getByTestId("run-capability-error")).toHaveCount(0);
  await expect(page.getByTestId("behavior-comparison-hydration-error")).toContainText("Temporary BehaviorRevisionComparison read failure");
  await expect(page.getByTestId("explanation-job-hydration-error")).toContainText("Temporary ExplanationJob read failure");
  await expect(page.getByRole("button", { name: "Generate explanation", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry saved revision comparison", exact: true }).click();
  await expect(page.getByTestId("behavior-revision-comparison")).toContainText(persistedBehaviorComparison.transition.replaceAll("_", " "));
  const restoredJobsResponse = page.waitForResponse(response => response.request().method() === "GET" && response.url().endsWith("/evidence/explanation-jobs"));
  await page.getByRole("button", { name: "Retry saved explanation job", exact: true }).click();
  const restoredJobs = await restoredJobsResponse;
  expect(restoredJobs.ok()).toBeTruthy();
  const jobs = await restoredJobs.json() as { job_id: string; kind: string; status: string; request: { run_id: string; sample: Record<string, number>; method: string }; output: { explanation_id: string } }[];
  await expect(page.getByTestId("explanation-job-hydration-error")).toHaveCount(0);
  const savedJob = page.getByTestId("explanation-job");
  await expect(savedJob).toHaveAttribute("data-state", "succeeded");
  const restoredJob = jobs.find(job => job.job_id === jobs[0]?.job_id);
  expect(restoredJob).toBeDefined();
  expect(restoredJob!.kind).toBe("explanation_generation");
  expect(restoredJob!.status).toBe("succeeded");
  await expect(savedJob).toHaveAttribute("data-job-id", restoredJob!.job_id);
  const latestExplanationResponse = await page.request.get(restoredJobs.url().replace(/explanation-jobs$/, "explanations/latest"));
  expect(latestExplanationResponse.ok()).toBeTruthy();
  expect((await latestExplanationResponse.json()).explanation_id).not.toBe(restoredJob!.output.explanation_id);
  // The newer direct explanation and the last asynchronous job are different objects.
  // Verify the deliberate duplicate-write protection, then recover the exact saved output.
  await expect(page.getByTestId("explanation-job-resume")).toContainText("Recover the saved job result.");
  await expect(page.getByRole("button", { name: "Generate explanation", exact: true })).toBeDisabled();
  await expect(page.getByTestId("behavior-results-hydration-error")).toContainText("Temporary BehaviorSpec results read failure");
  await expect(page.getByRole("button", { name: "Compare revisions", exact: true })).toBeDisabled();
  await expect(page.getByTestId("persisted-explanations-hydration-error")).toContainText("Temporary saved explanations read failure");
  await page.getByRole("button", { name: "Retry BehaviorSpec results", exact: true }).click();
  await expect(page.getByTestId("behavior-results-hydration-error")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Compare revisions", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "Retry saved explanations", exact: true }).click();
  await expect(page.getByTestId("persisted-explanations-hydration-error")).toHaveCount(0);
  expect(await page.locator('.comparison-choice input[type="checkbox"]').count()).toBeGreaterThanOrEqual(4);
  // Recovery reloads the explanation inventory, so first verify the independent inventory retry above.
  let generationPostCount = 0;
  let failFirstJobStatusRead = true;
  const resumedJobStatusUrls: string[] = [];
  await page.route("**/api/projects/evidence/explanation-jobs", async (route) => {
    if (route.request().method() === "POST") generationPostCount += 1;
    await route.continue();
  });
  const restoredOutputResponse = page.waitForResponse(response => response.request().method() === "GET" && response.url().endsWith(`/evidence/explanations/${restoredJob!.output.explanation_id}`));
  await page.getByRole("button", { name: "Recover saved job result", exact: true }).click();
  const restoredOutput = await restoredOutputResponse;
  expect(restoredOutput.ok()).toBeTruthy();
  const restoredExplanation = await restoredOutput.json();
  expect(restoredExplanation).toMatchObject({ explanation_id: restoredJob!.output.explanation_id, run_id: restoredJob!.request.run_id, sample: restoredJob!.request.sample });
  expect(restoredExplanation.explainer_key ?? restoredExplanation.family).toBe(restoredJob!.request.method);
  await expect(page.getByTestId("explanation-job-resume")).toHaveCount(0);
  await expect(savedJob).toHaveAttribute("data-job-id", restoredJob!.job_id);
  await expect(page.getByRole("button", { name: "Generate explanation", exact: true })).toBeEnabled();
  expect(generationPostCount).toBe(0);
  await page.route("**/api/projects/*/evidence/explanation-jobs/*", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    resumedJobStatusUrls.push(route.request().url());
    if (failFirstJobStatusRead) {
      failFirstJobStatusRead = false;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary ExplanationJob status read failure" }) });
      return;
    }
    await route.continue();
  });
  const generationResponsePromise = page.waitForResponse((response) => response.request().method() === "POST" && response.url().endsWith("/api/projects/evidence/explanation-jobs"));
  await page.getByRole("button", { name: "Generate explanation", exact: true }).click();
  const generationResponse = await generationResponsePromise;
  expect(generationResponse.ok()).toBeTruthy();
  const generatedJob = await generationResponse.json() as { job_id: string; status: string };
  await expect(page.getByTestId("explanation-job-resume")).toContainText("Temporary ExplanationJob status read failure");
  await expect(page.getByRole("button", { name: "Generate explanation", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Resume saved job", exact: true }).click();
  await expect(page.getByTestId("explanation-job")).toHaveAttribute("data-state", "succeeded");
  await expect(page.getByTestId("explanation-job").locator(".status-badge.status-success")).toHaveText("●Explanation saved");
  await expect(page.getByTestId("explanation-job-resume")).toHaveCount(0);
  expect(generationPostCount).toBe(1);
  expect(resumedJobStatusUrls.length).toBeGreaterThanOrEqual(2);
  expect(resumedJobStatusUrls.every((url) => url.endsWith(`/evidence/explanation-jobs/${generatedJob.job_id}`))).toBeTruthy();
  await page.getByRole("button", { name: "A", exact: true }).click();
  await expect(page.getByTestId("comparison-hydration-error")).toContainText("Temporary validation comparison read failure");
  await expect(page.getByRole("button", { name: "Compare study seeds", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry validation comparison", exact: true }).click();
  await expect(page.getByText("SAVED MODEL COMPARISON · VALIDATION ONLY", { exact: true })).toBeVisible();
  await expect(page.getByTestId("slice-hydration-error")).toContainText("Temporary SliceAnalysis read failure");
  await expect(page.getByRole("button", { name: "Run and persist slice", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Retry slice evidence", exact: true }).click();
  await expect(page.getByText("Validation slice", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "M", exact: true }).click();
  await expect(page.getByTestId("expert-correction-load-error")).toContainText("Temporary expert correction read failure");
  await page.getByRole("button", { name: "Retry expert correction", exact: true }).click();
  await expect(page.getByText(/Last correction:/)).toBeVisible();
  // The Lineage screen is reached through the restored real project view.
  await page.getByRole("button", { name: "P", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Persisted provenance graph", exact: true })).toBeVisible();
  await capture(page, screenshots, "15_lineage.png", page.getByRole("heading", { name: "Persisted provenance graph", exact: true }));
  let bundleReadFailed = false;
  await page.route(`**/api/projects/*/evidence/verification-bundles/*`, async (route) => {
    if (!bundleReadFailed) {
      bundleReadFailed = true;
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "Temporary VerificationBundle read failure" }) });
      return;
    }
    await route.continue();
  });
  // ReactFlow's fit-view geometry can place a node beyond the clipped canvas
  // after the persisted evidence graph grows; dispatch the node's real DOM
  // click rather than relying on viewport scrolling inside the clipped pane.
  await page.locator(".lineage-verification_bundle").first().evaluate((node) => node.dispatchEvent(new MouseEvent("click", { bubbles: true })));
  await expect(page.getByTestId("lineage-object-load-error")).toContainText("Temporary VerificationBundle read failure");
  await page.getByRole("button", { name: "Retry selected object", exact: true }).click();
  await expect(page.getByTestId("verification-bundle-record")).toBeVisible();
  await expect(page.getByText("Temporary VerificationBundle read failure", { exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "E", exact: true }).click();
  await expect(page.getByText("Temporary AssuranceCase read failure", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Retry AssuranceCase", exact: true }).click();
  await expect(page.getByTestId("assurance-case")).toBeVisible();
  await capture(page, screenshots, "19_close_reopen_restored.png", page.getByTestId("assurance-case"));

  // Persist capture provenance outside the product project. IDs are runtime
  // generated, while screenshots themselves show the shortened canonical IDs.
  const reopened = await page.request.post("http://127.0.0.1:8010/api/projects/open", { data: { path, read_only: true } });
  expect(reopened.ok()).toBeTruthy();
  await reopened.json();
  ids.reopen_session = "runtime-generated read-only reopen session";
  ids.object_types = ["DatasetContract", "FIS revision", "TrainingRun", "TrainingStudy", "Evaluation", "CalibrationTransform", "DecisionThresholdPolicy", "SelectivePredictionPolicy", "GeneralizationContract", "SliceAnalysis", "Explanation", "ExplanationCheck", "ExplanationReproducibilityAnalysis", "BehaviorSpec", "BehaviorSpecResult", "ExhaustiveLabResult", "ExpertCorrectionRevision", "FinalTestEvaluation", "AssuranceCase", "VerificationBundle"];
  await writeFile(runtimeEvidence, `${JSON.stringify(ids, null, 2)}\n`, "utf8");
});
