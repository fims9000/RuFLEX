import {expect, test} from "@playwright/test";
import {createHash} from "node:crypto";
import {readdir, readFile} from "node:fs/promises";
import {join} from "node:path";

const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const label = (en: string, russian: string) => ru ? russian : en;

async function inventory(root: string, prefix = ""): Promise<Record<string, string>> {
  const files: Record<string, string> = {};
  for (const entry of await readdir(join(root, prefix), {withFileTypes: true})) {
    const name = prefix + entry.name;
    if (entry.isDirectory()) {
      files[name + "/"] = "directory";
      Object.assign(files, await inventory(root, name + "/"));
    } else files[name] = createHash("sha256").update(await readFile(join(root, name))).digest("hex");
  }
  return files;
}

for (const theme of ["light", "dark"] as const) {
  test(`native parameter preview from real original and saved model, read-only / ${theme}`, async ({page}, info) => {
    test.setTimeout(120_000);
    const api = "http://127.0.0.1:8010/api/projects";
    const path = info.outputPath("scalar-project");
    async function post(route: string, data: object) {
      const r = await page.request.post(api + route, {data});
      expect(r.ok(), await r.text()).toBeTruthy();
      return r.status() === 204 ? undefined : r.json();
    }
    const {session_id} = await post("", {path, name: "Native scalar preview"});
    await post("/dataset/confirm", {session_id, task: "regression", target: "target",
      csv_text: "x,target\n" + Array.from({length: 40}, (_,i) => `${i},${i/10}\n`).join("")});
    const run = await post("/training/run", {session_id, model_kind: "flat_neuro_fuzzy", max_epochs: 2, seed: 42});
    const base = `/${session_id}/training/${run.run_id}/expert-rules`;
    const bounded = await post(base, {parent_revision_id: null, rules: [
      {feature: "x", operator: ">", threshold: 4, bound: "lower", value: 1}]});
    const child = await post(base + "/fine-tune", {revision_id: bounded.revision_id, epochs: 1});
    await post("/close", {session_id});
    await page.addInitScript(v => localStorage.setItem("ruflex.theme", v), theme);
    await page.goto("/");
    await page.getByLabel(label("Project path", "Папка проекта")).fill(path);
    await page.getByLabel(label("Read-only", "Только чтение"), {exact: true}).check();
    await page.getByRole("button", {name: label("Open project","Открыть проект"), exact:true}).click();
    const nav = page.getByRole("navigation", {name: label("Workbench navigation", "Разделы Studio")});
    await (ru ? nav.getByRole("button", {name:"Доказательства",exact:true}) : nav.getByTitle("EVIDENCE")).click();
    await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme",theme);
    await page.setViewportSize({width: 900,height: 900});
    if (await page.getByRole("button", {name: label("Hide properties", "Скрыть свойства"),exact:true}).isVisible()) await page.getByRole("button", {name: label("Hide properties", "Скрыть свойства"),exact:true}).click();
    const version = page.locator('[data-ruflex-action="expert_rules.select_revision"]');
    const ed = page.getByTestId("native-parameter-editor");
    const act = (name: string) => ed.locator(`[data-ruflex-action="native_edit.${name}"]`);
    await expect(version.locator("option")).toHaveCount(3);
    const before = await inventory(path);
    const requests: unknown[] = [];
    page.on("request", r => {if (r.url().endsWith("/native-parameters/preview")) requests.push(r.postDataJSON());});
    async function selectTensor(name: string) {
      const idx = await act("tensor").locator("option").filter({hasText: name}).getAttribute("value");
      await act("tensor").selectOption(idx!);
    }
    await act("open").click();
    await expect(ed).toContainText(run.model_artifact_sha256);
    await selectTensor("decision_layer.rule_bias");
    await act("value").fill("0.1");
    await act("add").click();
    await act("preview").click();
    await expect(ed.getByRole("alert")).toContainText("float32");
    await act("remove").click();
    await expect(act("preview")).toBeDisabled();
    await act("value").fill("-0");
    await act("add").click();
    await act("preview").evaluate(el => { (el as HTMLButtonElement).click(); (el as HTMLButtonElement).click(); });
    const result = ed.getByTestId("native-edit-result");
    await expect(result).toContainText("0x80000000");
    expect(requests).toHaveLength(2);
    await version.selectOption(child.revision_id);
    await expect(result).toHaveCount(0);
    await expect(act("value")).toHaveCount(0);
    await act("open").click();
    await expect(ed).toContainText(child.model_sha256);
    await selectTensor("stages.0.blocks.0.block.variables.0.membership.raw_spreads");
    await act("index").selectOption("1");
    await act("value").fill("-2.5");
    await act("add").click();
    const response = page.waitForResponse(r => r.url().endsWith("/native-parameters/preview"));
    await act("preview").click();
    const resultHttp = await response;
    expect(resultHttp.ok(),await resultHttp.text()).toBeTruthy();
    const data = await resultHttp.json();
    expect(data).toMatchObject({binding: {revision_id: child.revision_id, parent_model_sha256: child.model_sha256},
      bounds: bounded.rules, changes: [{index: [1], value: "-2.5", raw_after: {bits: "c0200000"}}], changed_count: 1});
    await expect(result).toContainText(data.changes[0].effective_after.decimal);
    await expect(result).toContainText(label("Preview only · unsaved","Предпросмотр · не сохранён"));
    expect(await ed.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    await ed.screenshot({path: info.outputPath(`native-preview-${theme}-narrow.png`)});
    expect(await inventory(path)).toEqual(before);
  });
}
