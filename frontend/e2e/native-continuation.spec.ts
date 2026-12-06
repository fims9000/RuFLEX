import { expect, test } from "@playwright/test";

const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const l = (english: string, russian: string) => ru ? russian : english;

for (const family of ["sigmoid", "deep"] as const) for (const editFirst of [false, true]) {
  test(`${family} regression: ${editFirst ? "edit then continue" : "continue original"}, inference, and reopen`, async ({ page }, info) => {
    test.setTimeout(120_000);
    const api = "http://127.0.0.1:8010/api/projects";
    const path = info.outputPath(`${family}-continuation`);
    const post = async (suffix: string, data: object) => {
      const response = await page.request.post(api + suffix, { data });
      expect(response.ok(), await response.text()).toBe(true);
      return response.status() === 204 ? undefined : response.json();
    };
    const { session_id } = await post("", { path, name: "Synthetic native continuation" });
    const csv_text = "x,z,target\n" + Array.from({ length: 64 }, (_, i) => `${i / 64},${(i % 7) / 7},${i / 128}\n`).join("");
    await post("/dataset/confirm", { session_id, csv_text, target: "target", task: "regression" });
    let run: any, planId: string | undefined, cell: string | undefined;
    if (family === "sigmoid") {
      run = await post("/training/run", { session_id, model_kind: "flat_neuro_fuzzy", membership_kind: "sigmoid", max_epochs: 2, seed: 42 });
    } else {
      const split = await post("/dataset/splits", { session_id, family: "RANDOM", split_seed: 42 });
      const saved = await post("/research/plans", { session_id, plan: { name: "Synthetic Deep", split_id: split.split_id, variants: [{ name: "Deep", model_kind: "deep_fuzzy_feature_learning", seeds: [42], max_epochs: 2, group_size: 1, hidden_stages: 2, decision_input_mode: "raw_and_all_stages" }] } });
      const identifier: string = saved.job_id;
      planId = identifier;
      await post("/research/start", { session_id, experiment_id: identifier });
      const viewUrl = `${api}/${session_id}/research/plans/${identifier}`;
      await expect.poll(async () => (await (await page.request.get(viewUrl)).json()).job.status, { timeout: 45_000 }).toBe("succeeded");
      const view = await (await page.request.get(viewUrl)).json();
      cell = view.cells[0].key;
      run = (await (await page.request.get(`${viewUrl}/cells/${cell}`)).json()).run;
    }
    await post("/close", { session_id });
    const forbidden: string[] = [];
    page.on("request", r => { if (r.method() === "POST" && /\/training\/run$|\/research\/start$|\/final-test$/.test(r.url())) forbidden.push(r.url()); });
    await page.route("**/api/projects/research/final-test", route => route.abort());
    const open = async () => {
      await page.getByLabel(l("Project path", "Папка проекта")).fill(path);
      const opened = page.waitForResponse(r => r.url().endsWith("/api/projects/open") && r.request().method() === "POST");
      await page.getByRole("button", { name: l("Open project", "Открыть проект"), exact: true }).click();
      const { session_id: sid } = await (await opened).json();
      const nav = page.getByRole("navigation", { name: l("Workbench navigation", "Разделы Studio") });
      if (family === "sigmoid") {
        await (ru ? nav.getByRole("button", { name: "Доказательства", exact: true }) : nav.getByTitle("EVIDENCE")).click();
      } else {
        await (ru ? nav.getByRole("button", { name: "Обучение", exact: true }) : nav.getByTitle("STUDIES", { exact: true })).click();
        if (!(await page.getByTestId("research-studio").isVisible())) await page.getByTestId("research-open").click();
        await page.getByTestId("research-plans").selectOption(planId!);
        await expect(page.getByTestId("research-status")).toHaveAttribute("data-status", "SUCCEEDED");
        await page.getByTestId(`research-inspect-${cell}`).click();
        await page.getByTestId("research-continuation-open").click();
      }
      return sid as string;
    };
    await page.goto("/");
    let sid = await open();
    const panel = page.getByTestId("strict-expert-rules");
    const revisions = panel.getByLabel(l("Model revision", "Версия модели"));
    await expect(panel.getByTestId("native-continuation-scope")).toBeVisible();
    await expect(revisions.locator("option")).toHaveCount(1);
    // Exercise the real exact scalar editor before continuing from the edited model.
    const editor = panel.getByTestId("native-parameter-editor");
    const native = (name: string) => editor.locator(`[data-ruflex-action="native_edit.${name}"]`);
    await expect(editor).toHaveCount(1);
    let edit: any = null;
    if (editFirst) {
      await native("open").click();
      await expect(editor.getByLabel(l("New raw value", "Новое исходное значение"))).toBeVisible();
      await expect(editor.locator("p").filter({hasText:l("Effective (", "Фактическое значение (")}).first()).toBeVisible();
      const key = family === "sigmoid" ? "stages.0.blocks.0.block.variables.0.membership.slopes"
        : "stages.1.blocks.0.block.variables.0.membership.raw_spreads";
      await expect(native("tensor").locator("option").filter({hasText:key})).toHaveCount(1);
      await native("tensor").selectOption((await native("tensor").locator("option").filter({hasText:key}).getAttribute("value"))!);
      await native("value").fill("-0.125");
      await native("add").click();
      const previewed = page.waitForResponse(r => r.url().endsWith("/native-parameters/preview") && r.request().method() === "POST");
      await native("preview").click();
      const previewResponse = await previewed;
      expect(previewResponse.ok(), await previewResponse.text()).toBe(true);
      const preview = await previewResponse.json();
      expect(preview.changes[0].raw_after.bits).toBe("be000000");
      const committed = page.waitForResponse(r => r.url().endsWith("/native-parameters/commit") && r.request().method() === "POST");
      await expect(native("commit")).toBeEnabled();
      await native("commit").click();
      const editResponse = await committed;
      expect(editResponse.status(), await editResponse.text()).toBe(201);
      edit = await editResponse.json();
      expect(edit.audit.producer).toBe("ruflex.studio.native_parameter_edit/v2");
      await expect(panel.getByTestId("native-saved-notice")).toBeVisible();
      await expect(revisions.locator("option")).toHaveCount(2);
      await revisions.selectOption(edit.revision_id);
    }
    await panel.locator('[data-ruflex-action="expert_rules.fine_tune_epochs"]').fill("2");
    const start = panel.locator('[data-ruflex-action="expert_rules.fine_tune"]');
    const started = page.waitForResponse(r => r.url().endsWith(`/training/${run.run_id}/expert-rules/jobs`) && r.request().method() === "POST");
    await start.click();
    const jobResponse = await started;
    expect(jobResponse.status()).toBe(201);
    expect(jobResponse.request().postDataJSON().revision_id).toBe(edit?.revision_id ?? null);
    await expect(revisions.locator("option")).toHaveCount(editFirst ? 3 : 2, { timeout: 45_000 });
    const child = await revisions.inputValue();
    expect(child).not.toBe("");
    if (edit) expect(child).not.toBe(edit.revision_id);
    const verify = async () => {
      const url = `${api}/${sid}/training/${run.run_id}/expert-rules`;
      const history = await (await page.request.get(url)).json();
      expect(history.revisions).toHaveLength(editFirst ? 2 : 1);
      expect(history.revisions[0].revision_id).toBe(child);
      expect(history.revisions[0].parent_revision_id).toBe(edit?.revision_id ?? null);
      expect(history.revisions[0].source_model_sha256).toBe(run.model_artifact_sha256);
      expect(history.revisions[0].model_sha256).not.toBe(edit?.model_sha256 ?? run.model_artifact_sha256);
      if (edit) expect(history.revisions[1]).toEqual(edit);
      return history.revisions[0].model_sha256 as string;
    };
    const digest = await verify();
    await panel.getByLabel("x", { exact: true }).fill("0.6");
    await panel.getByLabel("z", { exact: true }).fill("0.2");
    const predicted = page.waitForResponse(r => r.url().endsWith(`/training/${run.run_id}/expert-rules/predict`) && r.request().method() === "POST");
    await panel.locator('[data-ruflex-action="expert_rules.predict"]').click();
    const response = await predicted;
    expect(response.ok(), await response.text()).toBe(true);
    expect((await response.json()).model_sha256).toBe(digest);
    await page.getByRole("button", { name: l("Close", "Закрыть"), exact: true }).click();
    sid = await open();
    await revisions.selectOption(child);
    expect(await verify()).toBe(digest);
    if (family === "deep") {
      await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state", "LOCKED_NOT_EVALUATED");
      const view = await (await page.request.get(`${api}/${sid}/research/plans/${planId}`)).json();
      expect(view.cells).toHaveLength(1);
      expect(view.cells[0].run_id).toBe(run.run_id);
    }
    const integrity = await page.request.get(`${api}/${sid}/integrity`);
    expect((await integrity.json()).status).toBe("PASS");
    expect(forbidden).toEqual([]);
  });
}
