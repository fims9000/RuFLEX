// Bounded PR01 Windows acceptance scenario, adapted from the existing
// research-studio, research-deep and FIS browser routes. All mutating product
// operations use the real UI. The API is read only for persisted evidence.
// This is an additional narrow scenario, not a replacement of existing verifiers.
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { join, resolve } from "node:path";

const folder = process.env.RUFLEX_PR01_AUTO_DIR;
if (!folder) throw new Error("Missing isolated output path");
const work = resolve(folder);
const api = "http://127.0.0.1:18010/api/projects";
const evidence = join(work, "evidence");
const projects = join(work, "projects");
mkdirSync(evidence, { recursive: true });
mkdirSync(projects, { recursive: true });
const ordinaryRoot=join(projects,"ordinary");
const dump = (file: string, value: unknown) => writeFileSync(join(evidence, file), JSON.stringify(value, null, 2));
const get = async (page: Page, url: string) => {
  const response = await page.request.get(url);
  expect(response.status(), url).toBe(200);
  return response.json();
};
const post = (page: Page, suffix: string) => page.waitForResponse(r => r.url().endsWith(suffix) && r.request().method() === "POST");
const nav = (page: Page, name: string) => page.getByRole("navigation", { name: "Разделы Studio" }).getByRole("button", { name, exact: true });
const snap = async (page: Page, name: string, id?: string) => {
  if (id) await page.getByTestId(id).scrollIntoViewIfNeeded();
  await page.screenshot({path:join(evidence, name + ".png"), animations:"disabled"});
};
const setup = async (page: Page) => {
  await page.setViewportSize({width:1600,height:1000});
  // Refuse accidental TEST consumption in this acceptance route.
  // An attempted request also fails the test, even though no TEST runs.
  const guard = {requests:0};
  await page.route(/\/api\/projects\/(?:research|analyses)\/final-test$/, async route => {
    if (route.request().method() === "POST") { guard.requests++; await route.abort(); }
    else await route.continue();
  });
  return guard;
};
async function createAndImport(page: Page, root: string, name: string, file: string) {
  await page.goto("/");
  await page.getByLabel("Папка проекта").fill(root);
  await page.getByLabel("Название проекта").fill(name);
  await page.getByLabel("Тип нового проекта").selectOption("empty");
  const creating=post(page,"/api/projects");
  await page.getByRole("button",{name:"Создать проект",exact:true}).click();
  const created=await creating; expect(created.status()).toBe(201);
  const sid=(await created.json()).session_id as string;
  await nav(page,"Данные").click();
  const inspecting=post(page,"/api/projects/dataset/import/inspect");
  await page.getByLabel("Файл CSV или XLSX").setInputFiles(resolve("..","examples","release_01",file));
  expect((await inspecting).status()).toBe(200);
  await page.getByLabel("Целевой столбец",{exact:true}).selectOption("y");
  await page.getByLabel("Задача",{exact:true}).selectOption("regression");
  await page.getByLabel("Роль столбца group_id").selectOption("id");
  const importing=post(page,"/api/projects/dataset/import");
  await page.getByRole("button",{name:"Импортировать файл",exact:true}).click();
  const imported=await importing; expect(imported.status()).toBe(200);
  const data=await imported.json();
  expect(data.contract.target).toBe("y");
  expect(data.contract.task).toBe("regression");
  expect(data.contract.feature_columns).toEqual(["x1","x2","x3","x4"]);
  expect(data.contract.id_columns).toEqual(["group_id"]);
  expect((await get(page,`${api}/${sid}/dataset`)).profile.row_count).toBe(96);
  return sid;
}
async function reopen(page: Page, root: string) {
  await page.goto("/");
  await page.getByLabel("Папка проекта").fill(root);
  const opening=post(page,"/api/projects/open");
  await page.getByRole("button",{name:"Открыть проект",exact:true}).click();
  const opened=await opening; expect(opened.status()).toBe(200);
  return (await opened.json()).session_id as string;
}
async function openResearch(page: Page) {
  await nav(page,"Обучение").click();
  if (!(await page.getByTestId("research-studio").isVisible())) await page.getByTestId("research-open").click();
}

// Two consecutive actual ordinary ANFIS fits. Observe the real indeterminate
// indicator, then the actual saved epoch history and distinct run identities.
test("CLOSE main: two ANFIS fits and safe explanation entry", async ({page})=>{
  test.setTimeout(180_000);
  const guard=await setup(page);
  const sid=await createAndImport(page,ordinaryRoot,"PR01 CLOSE — два ANFIS","demo.csv");
  await nav(page,"Обучение").click();
  await page.getByLabel("Модель для обучения").selectOption("flat_neuro_fuzzy");
  await page.getByTestId("training-settings").locator("summary").click();
  await page.getByLabel("Эпохи",{exact:true}).fill("8");
  const runs:any[]=[];
  for(const seed of [17,19]) {
    await page.getByLabel("Случайное зерно обучения",{exact:true}).fill(String(seed));
    const button=page.locator('[data-ruflex-action="training.run"]');
    await expect(button).toBeEnabled();
    // Observe real insertion even if the request completes faster than a screenshot.
    await page.evaluate(()=>{
      const state=window as any;
      state.closeObserver?.disconnect();
      state.closeProgressSeen=false;
      state.closeObserver=new MutationObserver(records=>{
        if(document.querySelector('[data-testid="training-progress"]') || records.some(r=>Array.from(r.addedNodes).some(n=>n instanceof Element && (n.matches('[data-testid="training-progress"]')||n.querySelector('[data-testid="training-progress"]'))))) state.closeProgressSeen=true;
      });
      state.closeObserver.observe(document.body,{subtree:true,childList:true});
    });
    const waiting=post(page,"/api/projects/training/run");
    await button.click();
    const response=await waiting;
    expect(response.status()).toBe(201);
    const run=await response.json();
    expect(run.training_seed).toBe(seed);
    expect(run.trajectory.length).toBeGreaterThan(1);
    expect(Number.isFinite(run.validation_metrics.rmse)).toBe(true);
    expect(run.split.test_status).toBe("LOCKED_NOT_EVALUATED");
    await expect(page.getByTestId("trained-model-name")).toHaveAttribute("data-run-id",run.run_id);
    const status=page.getByTestId("training-status");
    await expect(status).toBeVisible();
    await expect(status).toHaveAttribute("data-state","completed");
    await expect(status).toContainText("Запуск завершён");
    await expect(page.getByTestId("training-progress")).toHaveCount(0);
    expect(await page.evaluate(()=> (window as any).closeProgressSeen)).toBe(true);
    runs.push({run_id:run.run_id,model_artifact_sha256:run.model_artifact_sha256,trajectory:run.trajectory,validation_metrics:run.validation_metrics,training_seed:seed,progress_seen:true});
    dump("ordinary-runs.json",runs);
    await snap(page,`anfis-${seed}`,"trained-model-name");
  }
  expect(runs[0].run_id).not.toBe(runs[1].run_id);
  const saved=await get(page,`${api}/${sid}/training/runs`);
  expect(saved.map((r:any)=>r.run_id).sort()).toEqual(runs.map(r=>r.run_id).sort());
  expect((await get(page,`${api}/${sid}/integrity`)).status).toBe("PASS");
  await page.getByRole("button",{name:"Объяснить прогноз",exact:true}).click();
  await expect(page.locator('[data-ruflex-action="explanation.generate"]')).toBeEnabled();
  await nav(page,"Обучение").click();
  await openResearch(page);
  await expect(page.getByTestId("research-studio")).toBeVisible();
  await snap(page,"safe-explanation-entry");
  expect(guard.requests).toBe(0);
});

test("CLOSE reopen: both saved ANFIS runs after actual START restart",async({page})=>{
  test.setTimeout(90_000);
  const guard=await setup(page);
  const before=JSON.parse(readFileSync(join(evidence,"ordinary-runs.json"),"utf8"));
  expect(before).toHaveLength(2);
  let fitRequests=0;
  page.on("request",r=>{if(r.method()==="POST" && /\/training\/run$/.test(r.url()))fitRequests++;});
  const sid=await reopen(page,ordinaryRoot);
  const after=[];
  for(const run of before){
    await nav(page,"Проект").click();
    const button=page.getByTestId("lineage-object-list").locator(`[data-lineage-object-id="${run.run_id}"]`);
    await expect(button).toBeVisible();await button.click();
    await expect(page.getByTestId("trained-model-name")).toHaveAttribute("data-run-id",run.run_id);
    const saved=await get(page,`${api}/${sid}/training/runs/${run.run_id}`);
    expect(saved.model_artifact_sha256).toBe(run.model_artifact_sha256);
    expect(saved.trajectory).toEqual(run.trajectory);
    expect(saved.validation_metrics).toEqual(run.validation_metrics);
    after.push({run_id:saved.run_id,model_artifact_sha256:saved.model_artifact_sha256,validation_metrics:saved.validation_metrics,trajectory:saved.trajectory});
    await snap(page,`reopened-${run.training_seed}`,"trained-model-name");
  }
  dump("ordinary-reopened.json",after);
  expect(fitRequests).toBe(0);expect(guard.requests).toBe(0);
  expect((await get(page,`${api}/${sid}/integrity`)).status).toBe("PASS");
});

// Reuse existing saved research, without another fit or any scientific TEST.
for(const suffix of ["positive","swap","interrupted","partial","damaged"]){
  test(`CLOSE reopen: saved ${suffix} Research`,async({page})=>{
    test.setTimeout(90_000);const guard=await setup(page);
    const fixture=JSON.parse(readFileSync(join(work,"fixture.json"),"utf8"));
    const sid=await reopen(page,join(projects,"research-"+suffix));
    if(suffix==="damaged"){
      await nav(page,"Проект").click();
      await expect(page.getByRole("alert").filter({hasText:"Проверьте целостность проекта"})).toBeVisible();
      await snap(page,"damaged-integrity");
    }
    await openResearch(page);
    await page.getByTestId("research-plans").selectOption(fixture.job_id);
    const url=`${api}/${sid}/research/plans/${fixture.job_id}`;
    if(["swap","damaged"].includes(suffix)){
      await expect(page.getByTestId("research-view-error")).toBeVisible();
      await expect(page.getByTestId("research-status")).toHaveCount(0);
      await expect(page.getByTestId("research-export")).toHaveCount(0);
      const response=await page.request.get(url);
      expect(response.status()).toBe(422);
      dump(suffix+"-error.json",await response.json());
    }else{
      const view=await get(page,url);
      if(suffix==="interrupted"){
        await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","USED_PARTIAL");
        await expect(page.getByText("Операция прервана.",{exact:false})).toBeVisible();
        expect(view.interrupted).toBe(true);expect(view.cells.every((c:any)=>c.final_test_id===null)).toBe(true);
        await expect(page.getByTestId("research-start")).toBeDisabled();
      }else if(suffix==="partial"){
        await expect(page.getByTestId("research-status")).toHaveAttribute("data-status","PARTIAL");
        await expect(page.getByTestId("research-partial")).toBeVisible();
      }else{
        await expect(page.getByTestId("research-status")).toHaveAttribute("data-status","SUCCEEDED");
        await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","LOCKED_NOT_EVALUATED");
        await expect(page.getByText("ZIP содержит исходные данные, включая отложенные строки. Для резервной копии сохраните папку проекта.",{exact:false})).toBeVisible();
        await page.getByTestId("research-inspect-2:17").click();
        const availableMethods = page.getByTestId("research-explain-method").locator("option");
        await expect.poll(async () => availableMethods.evaluateAll(options => options.map(option => (option as HTMLOptionElement).value).filter(value => value === "shap").length)).toBe(1);
        await expect.poll(async () => availableMethods.evaluateAll(options => options.map(option => (option as HTMLOptionElement).value).filter(value => value === "occlusion").length)).toBe(1);
        await expect(page.getByTestId("research-explain")).toBeEnabled();
        // Existing saved explanation is visible; no recomputation needed.
        await expect(page.getByTestId("research-explanation")).toBeVisible();
      }
      dump(suffix+"-view.json",view);
      // RESTORE re-enabled the legitimate, explicitly confirmed TEST action.
      // Do not open it on these historical read-only acceptance fixtures.
      if(suffix==="interrupted") await expect(page.getByTestId("research-final-test")).toHaveCount(0);
      else {
        await expect(page.getByTestId("research-final-test")).toBeVisible();
        await expect(page.getByTestId("research-final-test")).toBeDisabled();
        await expect(page.getByTestId("research-confirm-test")).not.toBeChecked();
      }
    }
    await snap(page,"research-"+suffix);
    expect(guard.requests).toBe(0);
  });
}
