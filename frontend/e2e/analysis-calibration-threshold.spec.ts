import { expect, test, type Page } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { CalibrationTransform, DecisionThresholdPolicy, FinalTestEvaluation } from "../src/api";

async function openDetails(page: Page, label: string) {
  const panel = page.locator("details").filter({ has: page.locator("summary", { hasText: new RegExp(`^${label}$`) }) });
  await expect(panel).toHaveCount(1);
  const summary = panel.locator("summary");
  await expect(summary).toBeVisible();
  if (!(await panel.evaluate(element => (element as HTMLDetailsElement).open))) await summary.click();
  await expect(panel).toHaveAttribute("open", "");
  return panel;
}

async function assertPolicyDetails(page: Page, calibration: CalibrationTransform, threshold: DecisionThresholdPolicy) {
  const c = await openDetails(page, "Calibration details");
  for (const value of [calibration.method, calibration.source_split, calibration.input_kind, calibration.calibration_id, `Coefficient: ${calibration.coefficient}`, `Intercept: ${calibration.intercept}`, calibration.fit_sample_identity, `n=${calibration.fit_sample_count}`, calibration.evaluation_id, calibration.run_id, calibration.test_status]) {
    await expect(c.getByText(value, { exact: false }).first()).toBeVisible();
  }
  const t = await openDetails(page, "Threshold details");
  for (const value of [threshold.threshold_id, threshold.probability_source, String(threshold.selected_threshold), threshold.candidate_rule, String(threshold.selection_result), threshold.fit_sample_identity, threshold.source_split, threshold.objective, threshold.calibration_id!, threshold.evaluation_id, threshold.run_id, threshold.test_status]) {
    await expect(t.getByText(value, { exact: false }).first()).toBeVisible();
  }
}

async function assertFinalDetails(page: Page, final: FinalTestEvaluation) {
  const panel = await openDetails(page, "Technical provenance");
  for (const value of ["Final-test evaluation · frozen policy", final.final_test_id, final.evaluation_id, final.run_id, final.calibration_id!, final.threshold_id!, final.probability_source, String(final.decision_threshold), final.policy_identity.slice(0, 36), (final.test_case_identity ?? final.test_sample_identity).slice(0, 36)]) {
    await expect(panel.getByText(value, { exact: false }).first()).toBeVisible();
  }
}


function projectPath(): string {
  return join(tmpdir(), `ruflex-analysis-${Date.now()}-${Math.random().toString(16).slice(2)}`);
}

function trainingCsv(): string {
  const rows = ["temperature,torque,target"];
  for (let index = 0; index < 80; index += 1) {
    const temperature = 8 + index * 0.55;
    const torque = 12 + (index * 13) % 75;
    const target = temperature + torque > 64 ? 1 : 0;
    rows.push(`${temperature.toFixed(2)},${torque.toFixed(2)},${target}`);
  }
  return `${rows.join("\n")}\n`;
}

test("PRODUCT-04 persists validation calibration and decision-threshold provenance", async ({ page }) => {
  test.setTimeout(60_000);
  const path = projectPath();
  let releaseCalibration: () => void = () => {};
  let calibrationStarted: () => void = () => {};
  const calibrationStartedPromise = new Promise<void>((resolve) => { calibrationStarted = resolve; });
  let calibrationRequests = 0;
  await page.route("**/api/projects/analyses/calibrations", async (route) => {
    calibrationRequests += 1;
    if (calibrationRequests === 1) {
      await route.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ code: "VALIDATION_FAILED", detail: "Validation calibration requires both target classes." }) });
      return;
    }
    calibrationStarted();
    await new Promise<void>((resolve) => { releaseCalibration = resolve; });
    await route.continue();
  });

  await page.goto("/");
  await page.getByLabel("Project path").fill(path);
  await page.getByLabel("Project name").fill("Calibration route");
  await page.getByRole("button", { name: "Create project", exact: true }).click();

  await page.getByRole("navigation", { name: "Workbench navigation" }).getByTitle("DATA").click();
  await page.getByLabel("CSV data").fill(trainingCsv());
  await page.getByRole("button", { name: "Inspect dataset", exact: true }).click();
  await page.getByRole("button", { name: "Confirm dataset contract", exact: true }).click();

  await page.getByRole("button", { name: "S", exact: true }).click();
  await page.getByLabel("Training model").selectOption("logistic_regression");
  await page.getByRole("button", { name: "Run real training", exact: true }).click();
  await expect(page.locator(".run-provenance")).toContainText("model artifact persisted", { timeout: 30_000 });

  await page.getByRole("button", { name: "A", exact: true }).click();
  await page.getByRole("button", { name: "Save validation evidence", exact: true }).click();
  await expect(page.getByText(/validation rows persisted/)).toBeVisible();

  await page.getByRole("button", { name: "Fit validation calibration", exact: true }).click();
  await expect(page.getByText("Validation calibration requires both target classes.")).toBeVisible();
  await expect(page.getByTestId("validation-policy-recovery")).toHaveCount(0);
  await page.getByRole("button", { name: "Fit validation calibration", exact: true }).click();
  await calibrationStartedPromise;
  await expect(page.getByRole("button", { name: /Select F1 threshold \(raw\)/ })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Save evaluation revision", exact: true })).toBeDisabled();
  const calibratedResponse = page.waitForResponse(r => r.url().endsWith("/api/projects/analyses/calibrations") && r.request().method() === "POST" && r.status() === 201);
  releaseCalibration();
  const calibration: CalibrationTransform = await (await calibratedResponse).json();
  expect(calibration.method).toBe("platt_scaling");
  expect(calibration.source_split).toBe("validation");
  expect(calibration.test_status).toBe("LOCKED_NOT_EVALUATED");
  expect(Number.isFinite(calibration.coefficient) && Number.isFinite(calibration.intercept)).toBe(true);
  await expect(page.getByText("Brier calibrated", { exact: true })).toBeVisible();
  await expect(page.getByText(/Platt transform/)).toBeVisible();

  let thresholdRequests = 0;
  await page.route("**/api/projects/analyses/thresholds", async (route) => {
    thresholdRequests += 1;
    if (thresholdRequests === 1) await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ code: "RESOURCE_NOT_FOUND", detail: "The selected calibration object does not exist." }) });
    else await route.continue();
  });
  await page.getByRole("button", { name: "Select F1 threshold (calibrated)", exact: true }).click();
  await expect(page.getByText("The selected calibration object does not exist.")).toBeVisible();
  await expect(page.getByTestId("validation-policy-recovery")).toHaveCount(0);
  const thresholdResponse = page.waitForResponse(r => r.url().endsWith("/api/projects/analyses/thresholds") && r.request().method() === "POST" && r.status() === 201);
  await page.getByRole("button", { name: "Select F1 threshold (calibrated)", exact: true }).click();
  const threshold: DecisionThresholdPolicy = await (await thresholdResponse).json();
  expect(threshold.calibration_id).toBe(calibration.calibration_id);
  expect(threshold.evaluation_id).toBe(calibration.evaluation_id);
  expect(threshold.source_split).toBe("validation");
  expect(threshold.probability_source).toBe("calibrated");
  expect(threshold.objective).toBe("f1");
  expect(threshold.test_status).toBe("LOCKED_NOT_EVALUATED");
  await expect(page.getByRole("heading", { name: "Probability → calibration → threshold → class", exact: true })).toBeVisible();
  await expect(page.getByText(/Final-test data remain locked/)).toBeVisible();
  await assertPolicyDetails(page, calibration, threshold);
  let finalPosts = 0;
  page.on("request", r => { if (r.method() === "POST" && r.url().endsWith("/api/projects/analyses/final-test")) finalPosts += 1; });
  await expect(page.getByRole("button", { name: "Evaluate frozen final test", exact: true })).toBeDisabled();
  await page.getByText(/I confirm this policy was frozen before final-test access/).click();
  const finalResponse = page.waitForResponse(r => r.url().endsWith("/api/projects/analyses/final-test") && r.request().method() === "POST" && r.status() === 201);
  await page.getByRole("button", { name: "Evaluate frozen final test", exact: true }).click();
  const final: FinalTestEvaluation = await (await finalResponse).json();
  expect(final.calibration_id).toBe(calibration.calibration_id);
  expect(final.threshold_id).toBe(threshold.threshold_id);
  expect(final.evaluation_id).toBe(threshold.evaluation_id);
  expect(final.probability_source).toBe("calibrated");
  expect(final.decision_threshold).toBe(threshold.selected_threshold);
  expect(final.split).toBe("test");
  expect(final.status).toBe("FINAL_TEST_EVALUATED");
  expect(finalPosts).toBe(1);
  await expect(page.getByRole("heading", { name: "Final-test evidence persisted separately", exact: true })).toBeVisible();
  await expect(page.getByText(/final-test rows evaluated with frozen policy/)).toBeVisible();
  await assertFinalDetails(page, final);

  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByLabel("Project path").fill(path);
  await page.getByRole("button", { name: "Open project", exact: true }).click();
  await page.getByRole("button", { name: "A", exact: true }).click();
  await expect(page.getByText("Brier calibrated", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Probability → calibration → threshold → class", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Final-test evidence persisted separately", exact: true })).toBeVisible();
  await expect(page.getByText(/final-test rows evaluated with frozen policy/)).toBeVisible();
  await assertPolicyDetails(page, calibration, threshold);
  await assertFinalDetails(page, final);
  await expect(page.getByRole("button", { name: "Refit calibration", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Reselect threshold", exact: true })).toBeDisabled();
  expect(finalPosts).toBe(1);
});

test("PRODUCT-07 persists a validation-only ACCEPT / REVIEW policy separately from class threshold", async ({ page }) => {
  test.setTimeout(60_000);
  const path = projectPath();
  await page.goto("/");
  await page.getByLabel("Project path").fill(path);
  await page.getByLabel("Project name").fill("Selective route");
  await page.getByRole("button", { name: "Create project", exact: true }).click();
  await page.getByRole("navigation", { name: "Workbench navigation" }).getByTitle("DATA").click();
  await page.getByLabel("CSV data").fill(trainingCsv());
  await page.getByRole("button", { name: "Inspect dataset", exact: true }).click();
  await page.getByRole("button", { name: "Confirm dataset contract", exact: true }).click();
  await page.getByRole("button", { name: "S", exact: true }).click();
  await page.getByLabel("Training model").selectOption("logistic_regression");
  await page.getByRole("button", { name: "Run real training", exact: true }).click();
  await expect(page.locator(".run-provenance")).toContainText("model artifact persisted", { timeout: 30_000 });
  await page.getByRole("button", { name: "A", exact: true }).click();
  let rejectFirstEvaluation = true;
  await page.route("**/api/projects/analyses/evaluations", async (route) => {
    if (rejectFirstEvaluation) {
      rejectFirstEvaluation = false;
      await route.fulfill({ status: 404, contentType: "application/json", body: JSON.stringify({ code: "RESOURCE_NOT_FOUND", detail: "The selected training run does not exist in this project." }) });
    } else await route.continue();
  });
  await page.getByRole("button", { name: "Save validation evidence", exact: true }).click();
  await expect(page.getByText("The selected training run does not exist in this project.")).toBeVisible();
  await expect(page.getByTestId("evaluation-recovery")).toHaveCount(0);
  await page.getByRole("button", { name: "Save validation evidence", exact: true }).click();
  await page.getByRole("button", { name: /Select F1 threshold \(raw\)/, exact: true }).click();
  let policyPosts = 0;
  let rejectFirstValidPolicy = true;
  await page.route("**/api/projects/analyses/selective-policies", async (route) => {
    policyPosts += 1;
    if (rejectFirstValidPolicy) {
      rejectFirstValidPolicy = false;
      await route.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ code: "VALIDATION_FAILED", detail: "DecisionThreshold does not belong to this Evaluation." }) });
    } else await route.continue();
  });
  await page.getByLabel("Selective confidence cutoff").fill("");
  await page.getByRole("button", { name: "Save ACCEPT / REVIEW policy", exact: true }).click();
  await expect(page.getByText(/confidence cutoff must be a finite number between 0.5 and 1.0/)).toBeVisible();
  expect(policyPosts).toBe(0);
  await expect(page.getByTestId("validation-policy-recovery")).toHaveCount(0);
  await page.getByLabel("Selective confidence cutoff").fill("0.80");
  await page.getByRole("button", { name: "Save ACCEPT / REVIEW policy", exact: true }).click();
  expect(policyPosts).toBe(1);
  await expect(page.getByText("DecisionThreshold does not belong to this Evaluation.")).toBeVisible();
  await expect(page.getByTestId("validation-policy-recovery")).toHaveCount(0);
  await page.getByRole("button", { name: "Save ACCEPT / REVIEW policy", exact: true }).click();
  expect(policyPosts).toBe(2);
  await expect(page.getByText("REVIEW BELOW 0.80", { exact: false })).toBeVisible();
  await expect(page.getByText(/class threshold/)).toHaveCount(2);
  await expect(page.getByText(/independent of the class threshold/)).toBeVisible();
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByLabel("Project path").fill(path);
  await page.getByRole("button", { name: "Open project", exact: true }).click();
  await page.getByRole("button", { name: "A", exact: true }).click();
  await expect(page.getByText("REVIEW BELOW 0.80", { exact: false })).toBeVisible();
});

test("PRODUCT-11 runs the safe condition-monitoring telemetry decision route", async ({ page }) => {
  test.setTimeout(60_000); const path = projectPath();
  await page.goto("/"); await page.getByLabel("Project path").fill(path); await page.getByLabel("Project name").fill("Condition monitoring"); await page.getByRole("button", { name: "Create project", exact: true }).click();
  await page.getByRole("navigation", { name: "Workbench navigation" }).getByTitle("DATA").click(); await page.getByLabel("CSV data").fill(trainingCsv()); await page.getByRole("button", { name: "Inspect dataset", exact: true }).click(); await page.getByRole("button", { name: "Confirm dataset contract", exact: true }).click();
  await page.getByRole("button", { name: "S", exact: true }).click(); await page.getByLabel("Training model").selectOption("logistic_regression"); await page.getByRole("button", { name: "Run real training", exact: true }).click(); await expect(page.locator(".run-provenance")).toContainText("model artifact persisted", { timeout: 30_000 });
  await page.getByRole("button", { name: "A", exact: true }).click(); await page.getByRole("button", { name: "Save validation evidence", exact: true }).click(); await page.getByRole("button", { name: /Select F1 threshold \(raw\)/ }).click(); await page.getByRole("button", { name: "Save ACCEPT / REVIEW policy", exact: true }).click();
  await page.getByRole("button", { name: "E", exact: true }).click();
  let demoPostCount = 0;
  await page.route("**/api/projects/evidence/condition-monitoring-demo", async (route) => { if (route.request().method() === "POST") demoPostCount += 1; await route.continue(); });
  await page.getByRole("button", { name: "Run telemetry demonstration", exact: true }).evaluate((button) => { button.dispatchEvent(new MouseEvent("click", { bubbles: true })); button.dispatchEvent(new MouseEvent("click", { bubbles: true })); });
  await expect(page.getByTestId("condition-monitoring-demo")).toContainText(/ACCEPT|REVIEW|OUT_OF_SCOPE/); await expect(page.getByTestId("condition-monitoring-demo")).toContainText(/no actuator command/i);
  expect(demoPostCount).toBe(1);
  await page.getByRole("button", { name: "Close", exact: true }).click(); await page.getByLabel("Project path").fill(path); await page.getByRole("button", { name: "Open project", exact: true }).click(); await page.getByRole("button", { name: "E", exact: true }).click(); await expect(page.getByTestId("condition-monitoring-demo")).toContainText(/ACCEPT|REVIEW|OUT_OF_SCOPE/);
});
