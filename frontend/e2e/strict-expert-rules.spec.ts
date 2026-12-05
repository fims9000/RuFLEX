import { expect, test } from "@playwright/test";
import { readFile } from "node:fs/promises";

const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const label = (english: string, russian: string) => ru ? russian : english;

for (const theme of ["dark", "light"] as const) {
  test(`mandatory forecast rules survive fine-tuning and reopening in ${theme} theme`, async ({ page }, testInfo) => {
    test.setTimeout(60_000);
    const root = testInfo.outputPath("expert-demo");
    const api = "http://127.0.0.1:8010/api/projects";
    const post = async (suffix: string, data: object) => {
      const response = await page.request.post(api + suffix, { data });
      expect(response.ok(), await response.text()).toBeTruthy();
      return response.status() === 204 ? undefined : response.json();
    };
    const project = await post("", { path: root, name: "Expert demo" });
    const session_id = project.session_id;
    const csv_text = "x,target\n" + Array.from({ length: 40 }, (_, index) => `${index / 40},${index / 80}\n`).join("");
    await post("/dataset/confirm", { session_id, csv_text, target: "target", task: "regression" });
    const run = await post("/training/run", { session_id, model_kind: "flat_neuro_fuzzy", max_epochs: 2, seed: 42 });
    await post("/close", { session_id });

    const open = async () => {
      await page.getByLabel(label("Project path", "Папка проекта")).fill(root);
      await page.getByRole("button", { name: label("Open project", "Открыть проект"), exact: true }).click();
      const navigation = page.getByRole("navigation", { name: label("Workbench navigation", "Разделы Studio") });
      const evidence = ru ? navigation.getByRole("button", { name: "Доказательства", exact: true }) : navigation.getByTitle("EVIDENCE");
      await evidence.click();
    };

    // Capture actual inspector response bytes to check the export, not a reconstructed JSON.
    const snapshots = new Map<string, string>();
    page.on('response', async response => {
      if (response.ok() && new URL(response.url()).pathname.endsWith('/expert-rules/native-rules')) {
        const json = await response.text();
        snapshots.set(JSON.parse(json).revision_id ?? 'original', json);
      }
    });
    await page.addInitScript(value => localStorage.setItem("ruflex.theme", value), theme);
    await page.goto("/");
    await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme", theme);
    await open();
    const panel = page.getByTestId("strict-expert-rules");
    const nativeRules = panel.getByTestId('native-trained-rules');
    async function downloadNative(selected: string | null, expectedModel?: string) {
      const button = nativeRules.locator('[data-ruflex-action="expert_rules.native_rules_export"]');
      await expect(button).toBeVisible();
      await expect.poll(() => snapshots.has(selected ?? 'original')).toBe(true);
      const event = page.waitForEvent('download');
      await button.click();
      const download = await event;
      expect(download.suggestedFilename()).toBe(`native-rules-${run.run_id}-${selected ?? 'original'}.json`);
      const path = await download.path();
      expect(path).toBeTruthy();
      const raw = await readFile(path!, 'utf8');
      expect(raw).toBe(snapshots.get(selected ?? 'original'));
      const snapshot = JSON.parse(raw);
      expect(snapshot.schema_version).toBe(1);
      expect(snapshot.source_run_id).toBe(run.run_id);
      expect(snapshot.revision_id).toBe(selected);
      if (expectedModel) expect(snapshot.model_sha256).toBe(expectedModel);
      expect(snapshot.preprocessing_sha256).toBe(run.preprocessing_artifact_sha256);
      expect(snapshot.rules_sha256).toMatch(/^[0-9a-f]{64}$/);
      expect(snapshot.editable).toBe(false);
      expect(snapshot.layers.flatMap((layer: any) => layer.rules).length).toBeGreaterThan(0);
      expect(snapshot.layers.flatMap((layer: any) => layer.variables).some((v: any) =>
        Object.keys(v.parameters).length && Object.keys(v.effective_parameters).length)).toBe(true);
      return snapshot;
    }
    await nativeRules.locator('summary').first().click();
    await expect(nativeRules.getByRole('heading', {name: /flat_feature_block/})).toBeVisible();
    await expect(nativeRules.getByRole('heading', {name: /flat_decision/})).toBeVisible();
    const originalSnapshot = await downloadNative(null, run.model_artifact_sha256);
    await nativeRules.locator('summary').first().click();
    const revision = panel.getByLabel(label("Model revision", "Версия модели"));
    const predict = panel.locator('[data-ruflex-action="expert_rules.predict"]');
    const field = panel.getByLabel("x", { exact: true });
    const results = panel.locator("tbody tr");

    await field.fill("0.8");
    await predict.click();
    await expect(results).toHaveCount(1);
    await panel.getByRole("button", { name: label("Add mandatory rule", "Добавить обязательное правило") }).click();
    await panel.getByLabel(label("Threshold", "Порог"), { exact: true }).fill("0.7");
    await panel.getByLabel(label("Bound value", "Значение границы"), { exact: true }).fill("1");
    let loseSaveResponse = true;
    const savedRequests: string[] = [];
    await page.route('**/expert-rules', async route => {
      if (route.request().method() === 'POST') {
        savedRequests.push(route.request().postDataJSON().request_id);
        if (loseSaveResponse) {
          loseSaveResponse = false;
          const response = await route.fetch();
          expect(response.status()).toBe(201);
          await route.abort('failed');
          return;
        }
      }
      await route.continue();
    });
    await panel.locator('[data-ruflex-action="expert_rules.save"]').evaluate(button => {
      button.dispatchEvent(new MouseEvent('click', {bubbles: true}));
      button.dispatchEvent(new MouseEvent('click', {bubbles: true}));
    });
    await panel.getByRole('button', {name: label('Recover exact request', 'Восстановить тот же запрос')}).click();
    await expect(revision.locator("option")).toHaveCount(2);
    expect(savedRequests).toHaveLength(2);
    expect(savedRequests[1]).toBe(savedRequests[0]);
    await page.unroute('**/expert-rules');
    const boundsRevision = await revision.inputValue();
    expect(boundsRevision).not.toBe('');
    await nativeRules.locator('summary').first().click();
    const boundsSnapshot = await downloadNative(boundsRevision, run.model_artifact_sha256);
    expect(boundsSnapshot.rules_sha256).toBe(originalSnapshot.rules_sha256);
    const emptyChanges = nativeRules.getByTestId('native-parameter-changes');
    await expect(emptyChanges.locator('summary')).toHaveText(/: 0$/);
    await emptyChanges.locator('summary').click();
    await expect(emptyChanges).toContainText(label('No stored parameter changes from the parent.', 'Сохранённые параметры модели не изменились относительно родителя.'));
    await nativeRules.locator('summary').first().click();
    await predict.click();
    await expect(results).toHaveCount(2);
    await expect(results.first().getByRole("cell").nth(3)).toHaveText("1");
    await expect(results.first()).toContainText("x > 0.7 → ≥ 1");

    await panel.getByRole("button", { name: label("Add mandatory rule", "Добавить обязательное правило") }).click();
    await panel.getByLabel(label("Threshold", "Порог"), { exact: true }).nth(1).fill("0.7");
    await panel.getByRole("combobox", { name: label("Bound type", "Тип границы"), exact: true }).nth(1).selectOption("upper");
    await panel.getByLabel(label("Bound value", "Значение границы"), { exact: true }).nth(1).fill("0.9");
    await panel.locator('[data-ruflex-action="expert_rules.save"]').click();
    await expect(panel.getByRole("alert")).toContainText("Conflicting expert rules");
    await expect(revision.locator("option")).toHaveCount(2);
    await panel.getByRole("button", { name: label("Remove rule from draft", "Удалить правило из черновика") }).nth(1).click();

    await field.fill("0.7");
    await predict.click();
    await expect(results).toHaveCount(3);
    await expect(results.first().getByRole("cell").last()).toHaveText("—");
    const tuningSettings = panel.getByTestId('expert-fine-tune-settings');
    const epochs = tuningSettings.locator('[data-ruflex-action="expert_rules.fine_tune_epochs"]');
    const rate = tuningSettings.locator('[data-ruflex-action="expert_rules.fine_tune_learning_rate"]');
    const batchSize = tuningSettings.locator('[data-ruflex-action="expert_rules.fine_tune_batch_size"]');
    const patience = tuningSettings.locator('[data-ruflex-action="expert_rules.fine_tune_patience"]');
    const resetSettings = tuningSettings.locator('[data-ruflex-action="expert_rules.fine_tune_reset"]');
    const startTune = tuningSettings.locator('[data-ruflex-action="expert_rules.fine_tune"]');
    await expect(rate).toHaveValue(String(run.learning_rate));
    await rate.fill('0');
    await expect(startTune).toBeDisabled();
    await resetSettings.click();
    await expect(rate).toHaveValue(String(run.learning_rate));
    await epochs.fill('2');
    await rate.fill('0.004');
    await batchSize.fill('7');
    await patience.fill('');
    const effectiveConfig = {learning_rate: .004, batch_size: 7, patience: null};
    const jobResponse = page.waitForResponse(response => response.request().method() === 'POST'
      && new URL(response.url()).pathname.endsWith('/expert-rules/jobs'));
    await startTune.click();
    const started = await jobResponse;
    expect(started.ok(), await started.text()).toBeTruthy();
    const requested = started.request().postDataJSON();
    expect(requested.revision_id).toBe(boundsRevision);
    expect(requested.epochs).toBe(2);
    expect(requested.config).toEqual(effectiveConfig);
    expect((await started.json()).request.config).toEqual(effectiveConfig);
    await expect(revision.locator("option")).toHaveCount(3);
    await expect(rate).toHaveValue('0.004');
    await expect(batchSize).toHaveValue('7');
    await expect(patience).toHaveValue('');
    await expect(epochs).toHaveValue('2');
    await expect(tuningSettings).toContainText(label('Inherited from saved training stage', 'Унаследовано из этапа дообучения'));
    const parameterChanges = panel.getByTestId('native-parameter-changes');
    await expect(parameterChanges.locator('summary')).toHaveText(/: [1-9][0-9]*$/);
    await nativeRules.locator('summary').first().click();
    await parameterChanges.locator('summary').click();
    await expect(parameterChanges).toContainText(label('Parent model', 'Модель родителя'));
    const tunedRevision = await revision.inputValue();
    expect(tunedRevision).not.toBe(boundsRevision);
    const tunedSnapshot = await downloadNative(tunedRevision);
    const pair = panel.getByTestId('expert-revision-comparison');
    const pairResult = pair.getByTestId('expert-revision-comparison-result');
    const pairBaseline = pair.locator('[data-ruflex-action="expert_rules.compare_baseline"]');
    const pairCandidate = pair.locator('[data-ruflex-action="expert_rules.compare_candidate"]');
    const comparePair = pair.locator('[data-ruflex-action="expert_rules.compare_versions"]');
    await pair.locator('summary').first().click();
    await expect(pairBaseline).toHaveValue('');
    await expect(pairCandidate).toHaveValue('');
    await pairBaseline.selectOption(boundsRevision);
    await pairCandidate.selectOption(tunedRevision);
    const pairResponse = page.waitForResponse(response => {
      const url = new URL(response.url());
      return url.pathname.endsWith('/expert-rules/compare') && url.searchParams.get('baseline_id') === boundsRevision
        && url.searchParams.get('candidate_id') === tunedRevision;
    });
    await comparePair.click();
    const exactPairResponse = await pairResponse;
    expect(exactPairResponse.ok()).toBeTruthy();
    const exactPair = await exactPairResponse.json();
    expect(exactPair.baseline.model_sha256).toBe(boundsSnapshot.model_sha256);
    expect(exactPair.candidate.model_sha256).toBe(tunedSnapshot.model_sha256);
    expect(exactPair.native_changes.length).toBeGreaterThan(0);
    await expect(pairResult).toContainText(tunedSnapshot.rules_sha256);
    await expect(pairResult).toContainText(label('No mandatory bound changes.', 'Обязательные границы не изменились.'));
    await expect(revision).toHaveValue(tunedRevision);
    await pairCandidate.selectOption(boundsRevision);
    await expect(pairResult).toHaveCount(0);
    await comparePair.click();
    await expect(pairResult).toContainText(label('No stored native parameter changes.', 'Сохранённые обученные параметры не изменились.'));
    await expect(revision).toHaveValue(tunedRevision);
    await pair.locator('summary').first().click();
    expect(tunedSnapshot.model_sha256).not.toBe(originalSnapshot.model_sha256);
    expect(tunedSnapshot.rules_sha256).not.toBe(originalSnapshot.rules_sha256);
    await nativeRules.locator('summary').first().click();
    await field.fill("0.8");
    await predict.click();
    await expect(results).toHaveCount(4);
    await expect(results.first()).toContainText("x > 0.7 → ≥ 1");

    await page.getByRole("button", { name: label("Close", "Закрыть"), exact: true }).click();
    await open();
    await expect(revision.locator("option")).toHaveCount(3);
    await revision.selectOption(tunedRevision);
    await expect(rate).toHaveValue('0.004');
    await expect(batchSize).toHaveValue('7');
    await expect(patience).toHaveValue('');
    await expect(results).toHaveCount(4);
    await expect(results.first()).toContainText("x > 0.7 → ≥ 1");
    // Reopening keeps the original model explicitly selectable. Select the
    // saved expert version before computing a batch or a validation comparison.
    const savedOptions = await revision.locator('option').evaluateAll(options =>
      options.map(option => (option as HTMLOptionElement).value));
    await revision.selectOption(savedOptions[1]);
    await panel.getByLabel(label('CSV inputs', 'Входы CSV')).fill('x\n0.7\n0.7000000000000001\n0.8\n');
    await panel.locator('[data-ruflex-action="expert_rules.batch"]').click();
    const batchResult = panel.getByTestId('expert-batch-result');
    await expect(batchResult).toContainText(label('Changed forecasts', 'Изменено прогнозов') + ': 2 / 3');
    const downloadEvent = page.waitForEvent('download');
    await panel.locator('[data-ruflex-action="expert_rules.batch_export"]').click();
    expect((await downloadEvent).suggestedFilename()).toMatch(/^expert-.*\.csv$/);
    await panel.locator('[data-ruflex-action="expert_rules.validation"]').click();
    await expect(batchResult).toContainText('VALIDATION');
    await expect(batchResult).toContainText('rmse');
    const packageDownload = page.waitForEvent('download');
    await panel.locator('[data-ruflex-action="expert_rules.package_export"]').click();
    const packageFile = await packageDownload;
    const packagePath = await packageFile.path();
    expect(packagePath).toBeTruthy();
    await panel.locator('[data-ruflex-action="expert_rules.package_verify"]').setInputFiles(packagePath!);
    await expect(panel).toContainText(label('Package verified', 'Пакет проверен'));
    await page.getByRole('button', {name: label('Close', 'Закрыть'), exact: true}).click();
    await open();
    await expect(panel.getByLabel(label('Saved batch', 'Сохранённый пакет')).locator('option')).toHaveCount(3);
    await page.setViewportSize({width: 900, height: 900});
    const hideProperties = page.getByRole('button', {name: label('Hide properties', 'Скрыть свойства'), exact: true});
    if (await hideProperties.isVisible()) await hideProperties.click();
    const batches = panel.getByLabel(label('Saved batch', 'Сохранённый пакет'));
    const values = await batches.locator('option').evaluateAll(options =>
      options.map(option => (option as HTMLOptionElement).value));
    await batches.selectOption(values[1]);
    await expect(panel.getByTestId('expert-batch-result')).toBeVisible();
    await panel.getByTestId('expert-batch-result').scrollIntoViewIfNeeded();
    await page.screenshot({path: testInfo.outputPath('expert-workflow-complete.png'), fullPage: true});
    const batchId = await batches.inputValue();
    const navigation = page.getByRole('navigation', {name: label('Workbench navigation', 'Разделы Studio')});
    await (ru ? navigation.getByRole('button', {name:'Проект', exact:true}) : navigation.getByTitle('PROJECT')).click();
    await page.getByTestId('lineage-object-list').locator(`[data-lineage-object-id="${batchId}"]`).click();
    await expect(panel.getByLabel(label('Saved batch', 'Сохранённый пакет'))).toHaveValue(batchId);
    await expect(panel.getByTestId('expert-batch-result')).toContainText('VALIDATION');
    await expect(revision).toHaveValue(savedOptions[1]);
    await nativeRules.locator('summary').first().click();
    await downloadNative(savedOptions[1]);
    const firstRule = nativeRules.locator('section details').first();
    await firstRule.locator('summary').click();
    await expect.poll(() => nativeRules.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    await page.screenshot({path: testInfo.outputPath('native-rules-narrow.png'), fullPage: true});
    await pair.locator('summary').first().click();
    await pairBaseline.selectOption(tunedRevision);
    await pairCandidate.selectOption(boundsRevision);
    await comparePair.click();
    await expect(pairResult).toContainText(boundsSnapshot.rules_sha256);
    await expect.poll(() => pair.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    await expect.poll(() => pairResult.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    await expect.poll(() => tuningSettings.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    await page.screenshot({path: testInfo.outputPath('expert-comparison-narrow.png'), fullPage: true});
    await page.getByRole('button', {name: label('Close', 'Закрыть'), exact: true}).click();
    await expect(panel).toHaveCount(0);
    await page.getByLabel(label('Read-only', 'Только чтение'), {exact: true}).check();
    await open();
    await revision.selectOption(savedOptions[1]);
    await nativeRules.locator('summary').first().click();
    await downloadNative(savedOptions[1]);
    await expect(panel.locator('[data-ruflex-action="expert_rules.save"]')).toBeDisabled();
    await expect(rate).toBeDisabled();
    await expect(startTune).toBeDisabled();
    await pair.locator('summary').first().click();
    await expect(pairBaseline).toHaveValue('');
    await expect(pairCandidate).toHaveValue('');
    await pairBaseline.selectOption(boundsRevision);
    await pairCandidate.selectOption(tunedRevision);
    await comparePair.click();
    await expect(pairResult).toContainText(tunedSnapshot.rules_sha256);
    await expect(revision).toHaveValue(savedOptions[1]);
  });
}
