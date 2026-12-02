import { expect, test } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { tmpdir } from "node:os";

// Real native UI flow, isolated synthetic data, no FINAL-TEST.
test("PB02: Deep hierarchy, native training, inspection, reopen and export", async ({page},info) => {
  test.setTimeout(300_000);
  test.skip(process.env.VITE_RUFLEX_UI_LANG !== "ru", "Run with VITE_RUFLEX_UI_LANG=ru");
  const output=resolve(process.env.RUFLEX_PB02_EVIDENCE_DIR??info.outputDir);mkdirSync(output,{recursive:true});
  const projectPath=join(tmpdir(),`ruflex-pb02-${Date.now()}`);
  const errors:string[]=[]; const operations:unknown[]=[]; let testRequests=0;
  page.on("pageerror",e=>errors.push(e.message));
  page.on("request",r=>{if(r.method()==="POST"&&r.url().endsWith("/final-test"))testRequests++;});
  page.on("response",r=>{if(r.url().includes("/research/"))operations.push({url:r.url(),status:r.status(),method:r.request().method()});});
  // Fail closed on any accidental UI TEST request, not just an assertion after it.
  await page.route("**/api/projects/research/final-test",r=>r.abort());
  const post=(suffix:string)=>page.waitForResponse(r=>r.url().endsWith(suffix)&&r.request().method()==="POST");
  const nav=(name:string)=>page.getByRole("navigation",{name:"Разделы Studio"}).getByRole("button",{name,exact:true});
  const snap=async(name:string,id:string)=>{await page.getByTestId(id).scrollIntoViewIfNeeded();await page.screenshot({path:join(output,name+".png"),animations:"disabled"});};
  try {
    await page.setViewportSize({width:1600,height:1000});await page.goto("/");
    await page.getByLabel("Папка проекта").fill(projectPath);await page.getByLabel("Название проекта").fill("PB02 Deep — synthetic");await page.getByLabel("Тип нового проекта").selectOption("empty");
    const creating=post("/api/projects");await page.getByRole("button",{name:"Создать проект",exact:true}).click();expect((await creating).status()).toBe(201);
    await nav("Данные").click();const inspecting=post("/api/projects/dataset/import/inspect");await page.getByLabel("Файл CSV или XLSX").setInputFiles(resolve("..","examples","research_studio","product-build-02-synthetic.csv"));expect((await inspecting).status()).toBe(200);
    await page.getByLabel("Целевой столбец",{exact:true}).selectOption("y");await page.getByLabel("Задача",{exact:true}).selectOption("regression");await page.getByLabel("Роль столбца group_id").selectOption("id");
    const importing=post("/api/projects/dataset/import");await page.locator('[data-ruflex-action="dataset.continue"]').click();const imported=await importing;expect(imported.status()).toBe(200);expect((await imported.json()).contract.feature_columns).toEqual(["x1","x2","x3","x4"]);
    await page.getByTestId("research-open").click();await page.getByTestId("research-split-family").selectOption("GROUP");await page.getByTestId("research-group").selectOption("group_id");await page.getByTestId("research-create-split").click();
    const drafts=page.getByTestId("research-variant");for(let i=0;i<(process.env.VITE_RUFLEX_WINDOWS_ALPHA==="1"?1:2);i++)await drafts.first().getByRole("button",{name:"Удалить"}).click();
    await page.getByTestId("research-add-kind").selectOption("gradient_boosting");await page.getByTestId("research-add").click();await page.getByTestId("research-n_estimators-2").fill("50");
    const modes=["final_only","all_stages","raw_and_final","raw_and_all_stages","final_only"];
    for(let i=0;i<modes.length;i++){const j=i+3;await page.getByTestId("research-add-kind").selectOption("deep_fuzzy_feature_learning");await page.getByTestId("research-add").click();await drafts.nth(j).getByLabel("Имя варианта").fill(i===4?"compact one stage":modes[i]);await page.getByTestId(`research-decision-mode-${j}`).selectOption(modes[i]);if(i===4)await page.getByTestId(`research-deep-preset-${j}`).selectOption("compact");else await page.getByTestId(`research-coverage-${j}`).selectOption("prototype_coverage");}
    for(let i=0;i<8;i++){await page.getByTestId(`research-seeds-${i}`).fill("17");if(i!==2)await page.getByTestId(`research-max_epochs-${i}`).fill("12");}
    await expect(page.getByTestId("research-fit-count")).toContainText("8");await snap("01-topology","research-deep-config-6");
    const saving=post("/api/projects/research/plans");await page.getByTestId("research-save").click();const saved=await saving;expect(saved.status()).toBe(201);const job=await saved.json();
    const starting=post("/api/projects/research/start");await page.getByTestId("research-start").click();expect((await starting).status()).toBe(202);await expect(page.getByTestId("research-status")).toHaveAttribute("data-status","SUCCEEDED",{timeout:150_000});await expect(page.getByTestId("research-status")).toContainText("8/8");await snap("02-validation","research-status");
    await page.getByTestId("research-inspect-6:17").click();await page.getByTestId("research-deep-inspect").click();await expect(page.getByTestId("research-deep-inspection")).toContainText("raw_and_all_stages");await snap("03-trace","research-deep-inspection");
    const rulesDownload=page.waitForEvent("download");await page.locator('[data-ruflex-action="research.rules.download"]').click();await (await rulesDownload).saveAs(join(output,"learned-deep-rules.txt"));const rulesText=readFileSync(join(output,"learned-deep-rules.txt"),"utf8");expect(rulesText).toContain("Model SHA-256:");expect(rulesText).toContain("ЕСЛИ");expect(rulesText).toContain("VALIDATION");
    const savingTrace=post("/api/projects/research/deep-inspection");await page.getByTestId("research-deep-save").click();const savedTrace=await savingTrace;expect(savedTrace.status()).toBe(200);const trace=await savedTrace.json();writeFileSync(join(output,"native-trace.json"),JSON.stringify(trace,null,2));await expect(page.getByTestId("research-deep-saved")).toBeVisible();
    await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","LOCKED_NOT_EVALUATED");
    await page.getByRole("button",{name:"Закрыть",exact:true}).click();await page.getByLabel("Папка проекта").fill(projectPath);const reopening=post("/api/projects/open");await page.getByRole("button",{name:"Открыть проект",exact:true}).click();const opened=await reopening;expect(opened.status()).toBe(200);const sid=(await opened.json()).session_id;
    await nav("Обучение").click();if(!(await page.getByTestId("research-studio").isVisible()))await page.getByTestId("research-open").click();await page.getByTestId("research-plans").selectOption(job.job_id);await expect(page.getByTestId("research-status")).toHaveAttribute("data-status","SUCCEEDED");await expect(page.getByTestId("research-status")).toContainText("8/8");await page.getByTestId("research-inspect-6:17").click();await expect(page.getByTestId("research-deep-saved")).toBeVisible();await snap("04-reopened","research-deep-inspection");
    const downloading=page.waitForEvent("download");await page.getByTestId("research-export").click();await (await downloading).saveAs(join(output,"research-export.zip"));
    const integrity=await page.request.get(`http://127.0.0.1:8010/api/projects/${sid}/integrity`);expect(integrity.status()).toBe(200);expect((await integrity.json()).status).toBe("PASS");
    expect(testRequests).toBe(0);expect(errors).toEqual([]);
  } finally {writeFileSync(join(output,"browser-operations.json"),JSON.stringify({projectPath,operations,errors,testRequests},null,2));}
});
