import { expect, test } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { tmpdir } from "node:os";

// One real Russian Studio walkthrough. No mock responses, no old science data.
test("Research Studio: import, matrix, real fits, FNF, XAI, final test, reopen, export", async ({ page }, info) => {
  test.setTimeout(300_000);
  test.skip(process.env.VITE_RUFLEX_UI_LANG !== "ru", "Run the single demonstration with VITE_RUFLEX_UI_LANG=ru");
  const output = resolve(process.env.RUFLEX_RESEARCH_DEMO_OUTPUT ?? info.outputDir);
  mkdirSync(output, { recursive: true });
  const projectPath = process.env.RUFLEX_RESEARCH_DEMO_PROJECT ?? join(tmpdir(), `ruflex-research-demo-${Date.now()}`);
  const apiLog: unknown[] = [], browserErrors: string[] = [];
  page.on("pageerror", error => browserErrors.push(error.message));
  page.on("response", response => { if(response.url().includes("/api/projects/research/")||response.url().includes("/research/plans/")) apiLog.push({url:response.url(),status:response.status(),method:response.request().method()}); });
  const nav = (name:string) => page.getByRole("navigation",{name:"Разделы Studio"}).getByRole("button",{name,exact:true});
  const post = (suffix:string) => page.waitForResponse(r=>r.url().endsWith(suffix)&&r.request().method()==="POST");
  const snap = async(name:string, id?:string) => {if(id) await page.getByTestId(id).scrollIntoViewIfNeeded();await page.screenshot({path:join(output,name+".png"),animations:"disabled"});};
  try {
    await page.setViewportSize({width:1600,height:1000}); await page.goto("/");
    await page.getByLabel("Папка проекта").fill(projectPath);
    await page.getByLabel("Название проекта").fill("Research Studio — демонстрация");
    await page.getByLabel("Тип нового проекта").selectOption("empty");
    const creating=post("/api/projects"); await page.getByRole("button",{name:"Создать проект",exact:true}).click(); expect((await creating).status()).toBe(201);
    await nav("Данные").click();
    const inspecting=post("/api/projects/dataset/import/inspect"); await page.getByLabel("Файл CSV или XLSX").setInputFiles(resolve("..","examples","research_studio","research-studio-demo.csv"));expect((await inspecting).status()).toBe(200);
    await page.getByLabel("Целевой столбец",{exact:true}).selectOption("response");
    await page.getByLabel("Задача",{exact:true}).selectOption("regression"); await page.getByLabel("Роль столбца batch_id").selectOption("id");
    const importing=post("/api/projects/dataset/import");await page.locator('[data-ruflex-action="dataset.continue"]').click();const imported=await importing;expect(imported.status()).toBe(200);const contract=(await imported.json()).contract;expect(contract.feature_columns).toHaveLength(8);expect(contract.id_columns).toEqual(["batch_id"]);
    await expect(page.getByTestId("research-open")).toBeVisible();await page.getByTestId("research-open").click();
    await page.getByTestId("research-split-family").selectOption("GROUP");await page.getByTestId("research-group").selectOption("batch_id");await page.getByTestId("research-create-split").click();
    // Windows starts without the optional RF variant. The test still exercises
    // the same seven variants and nine fits as before, in the same order.
    if(process.env.VITE_RUFLEX_WINDOWS_ALPHA==="1"){
      const drafts=page.getByTestId("research-variant");
      await drafts.nth(1).getByRole("button",{name:"Удалить"}).click();
      await drafts.nth(1).getByRole("button",{name:"Удалить"}).click();
      await page.getByTestId("research-add-kind").selectOption("random_forest");await page.getByTestId("research-add").click();
      for(let j=0;j<2;j++){await page.getByTestId("research-add-kind").selectOption("flat_neuro_fuzzy");await page.getByTestId("research-add").click();}
      await page.getByTestId("research-coverage-3").selectOption("prototype_coverage");
    }
    for(const kind of ["decision_tree","gradient_boosting","mlp"]){await page.getByTestId("research-add-kind").selectOption(kind);await page.getByTestId("research-add").click();}
    await page.getByTestId("research-n_estimators-1").fill("30");await page.getByTestId("research-n_estimators-5").fill("30");
    for(const i of [2,3,6])await page.getByTestId(`research-max_epochs-${i}`).fill("12");
    await page.getByTestId("research-hidden_units-6").fill("16");
    await expect(page.getByTestId("research-fit-count")).toContainText("9");
    await snap("01-plan","research-save");
    const saving=post("/api/projects/research/plans");await page.getByTestId("research-save").click();const saved=await saving;expect(saved.status()).toBe(201);const job=await saved.json();
    const starting=post("/api/projects/research/start");await page.getByTestId("research-start").click();expect((await starting).status()).toBe(202);
    await expect(page.getByTestId("research-status")).toHaveAttribute("data-status","SUCCEEDED",{timeout:150_000});await expect(page.getByTestId("research-status")).toContainText("9/9"); await snap("02-validation","research-status");
    await page.getByTestId("research-inspect-2:42").click();await page.getByTestId("research-fnf").click();await expect(page.getByTestId("research-fnf-structure")).toBeVisible(); await snap("03-fnf-legacy","research-fnf-structure");
    await page.getByTestId("research-inspect-3:42").click();await page.getByTestId("research-fnf").click();await expect(page.getByTestId("research-fnf-structure")).toContainText("8/8");await snap("04-fnf-coverage","research-fnf-structure");
    const rulesDownload=page.waitForEvent("download");await page.locator('[data-ruflex-action="research.rules.download"]').click();const ruleFile=await rulesDownload;await ruleFile.saveAs(join(output,"learned-flat-rules.txt"));const rulesText=readFileSync(join(output,"learned-flat-rules.txt"),"utf8");expect(rulesText).toContain("Model SHA-256:");expect(rulesText).toContain("ЕСЛИ");expect(rulesText).toContain("VALIDATION");
    await page.getByTestId("research-explain-method").selectOption("occlusion");const explaining=post("/api/projects/research/explain");await page.getByTestId("research-explain").click();expect((await explaining).status()).toBe(200);await expect(page.getByTestId("research-explanation")).toContainText("Доступные проверки пройдены");await snap("05-explanation","research-explanation");
    await page.getByTestId("research-confirm-test").check();const finalizing=post("/api/projects/research/final-test");await page.getByTestId("research-final-test").click();expect((await finalizing).status()).toBe(202);await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","USED",{timeout:60_000});await snap("06-test");
    await page.getByRole("button",{name:"Закрыть",exact:true}).click();await page.getByLabel("Папка проекта").fill(projectPath);const reopening=post("/api/projects/open");await page.getByRole("button",{name:"Открыть проект",exact:true}).click();expect((await reopening).status()).toBe(200);const reopened=(await (await reopening).json()).session_id;
    await nav("Обучение").click();if(!(await page.getByTestId("research-studio").isVisible()))await page.getByTestId("research-open").click();await page.getByTestId("research-plans").selectOption(job.job_id);await expect(page.getByTestId("research-status")).toHaveAttribute("data-status","SUCCEEDED");await expect(page.getByTestId("research-status")).toContainText("9/9");await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","USED");await snap("07-reopened","research-status");
    const downloading=page.waitForEvent("download");await page.getByTestId("research-export").click();await (await downloading).saveAs(join(output,"research-export.zip"));
    const integrity=await page.request.get(`http://127.0.0.1:8010/api/projects/${reopened}/integrity`);expect(integrity.status()).toBe(200);const integrityReport=await integrity.json();writeFileSync(join(output,"integrity.json"),JSON.stringify(integrityReport,null,2));expect(integrityReport.status).toBe("PASS");
    const view=await page.request.get(`http://127.0.0.1:8010/api/projects/${reopened}/research/plans/${job.job_id}`);writeFileSync(join(output,"experiment.json"),JSON.stringify(await view.json(),null,2));
    expect(browserErrors).toEqual([]);
  } finally {writeFileSync(join(output,"browser-operations.json"),JSON.stringify({projectPath,apiLog,browserErrors},null,2));}
});
