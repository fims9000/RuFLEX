// Addressed Windows parity acceptance, using real UI and already trained
// disposable fixtures. Only one new synthetic final TEST is authorized here.
import {expect, test, type Page} from "@playwright/test";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join, resolve} from "node:path";
const work=resolve(process.env.RUFLEX_PR01_AUTO_DIR!);
const api="http://127.0.0.1:18010/api/projects";
const evidence=join(work,"evidence"); mkdirSync(evidence,{recursive:true});
const root=join(work,"projects","parity-test");
const generationPath="/api/projects/evidence/explanation-jobs";
const checkPath="/api/projects/evidence/explanation-check-jobs";
async function savedJob(page:Page,sid:string,id:string){
  let saved:any;
  await expect.poll(async()=>{saved=await get(page,`${api}/${sid}/evidence/explanation-jobs/${id}`);return saved.status;},{timeout:120000}).toMatch(/^(succeeded|failed|cancelled)$/);
  expect(saved.status,JSON.stringify(saved)).toBe("succeeded");
  const job=page.getByTestId("explanation-job");await expect(job).toHaveAttribute("data-job-id",id,{timeout:60000});
  const resume=page.getByRole("button",{name:/^(Проверить состояние задачи|Открыть сохранённый результат)$/});
  if(await resume.isVisible() && await resume.isEnabled())await resume.click();
  await expect(job).toHaveAttribute("data-state","succeeded",{timeout:120000});
  return saved;
}
const dump=(name:string,value:unknown)=>writeFileSync(join(evidence,name+".json"),JSON.stringify(value,null,2));
const read=(name:string)=>JSON.parse(readFileSync(join(evidence,name+".json"),"utf8"));
const nav=(page:Page,name:string)=>page.getByRole("navigation",{name:"Разделы Studio"}).getByRole("button",{name,exact:true});
const button=(page:Page,action:string)=>page.locator(`[data-ruflex-action="${action}"]`);
const post=(page:Page,suffix:string)=>page.waitForResponse(r=>r.url().endsWith(suffix)&&r.request().method()==="POST");
async function get(page:Page,url:string){const r=await page.request.get(url);expect(r.status(),url).toBe(200);return r.json();}
async function snap(page:Page,name:string,selector:string){await page.locator(selector).first().scrollIntoViewIfNeeded();await page.screenshot({path:join(evidence,name+".png"),animations:"disabled"});}
async function open(page:Page,path:string){await page.goto("/");await page.getByLabel("Папка проекта").fill(path);const pending=post(page,"/api/projects/open");await button(page,"project.open").click();const r=await pending;expect(r.status()).toBe(200);return (await r.json()).session_id as string;}
async function close(page:Page){await page.getByRole("button",{name:"Закрыть",exact:true}).click();await expect(button(page,"project.create")).toBeEnabled();}
async function guard(page:Page,allowAnalysis=false){const attempts={count:0,authorized:0};await page.route(/\/api\/projects\/(?:research|analyses)\/final-test$/,async r=>{if(r.request().method()==="POST"&&(!allowAnalysis||r.request().url().includes("/research/"))){attempts.count++;await r.abort();}else {if(r.request().method()==="POST")attempts.authorized++;await r.continue();}});return attempts;}

test("PARITY main: ordinary frozen binary TEST",async({page})=>{
  test.setTimeout(180000);await page.setViewportSize({width:1366,height:768});const forbidden=await guard(page,true);
  await page.goto("/");await page.getByLabel("Папка проекта").fill(root);await page.getByLabel("Название проекта").fill("Синтетическая проверка TEST");await page.getByLabel("Тип нового проекта").selectOption("empty");
  const created=post(page,"/api/projects");await button(page,"project.create").click();const c=await created;expect(c.status()).toBe(201);const sid=(await c.json()).session_id;
  await nav(page,"Данные").click();const lines=["a,b,c,target"];for(let i=0;i<80;i++){const a=i/10,b=(i*17%31)/10,c=(i*7%19)/10;lines.push(`${a},${b},${c},${a+b-c>4?1:0}`);}
  const inspected=post(page,"/api/projects/dataset/import/inspect");await page.getByLabel("Файл CSV или XLSX").setInputFiles({name:"synthetic.csv",mimeType:"text/csv",buffer:Buffer.from(lines.join("\n"))});expect((await inspected).status()).toBe(200);
  await page.getByLabel("Целевой столбец",{exact:true}).selectOption("target");await page.getByLabel("Задача",{exact:true}).selectOption("binary_classification");
  const imported=post(page,"/api/projects/dataset/import");await page.getByRole("button",{name:"Импортировать файл",exact:true}).click();expect((await imported).status()).toBe(200);
  await nav(page,"Обучение").click();const select=page.getByLabel("Модель для обучения");for(const model of ["logistic_regression","decision_tree","random_forest","gradient_boosting","mlp","flat_neuro_fuzzy"])await expect(select.locator(`option[value="${model}"]`)).toHaveCount(1);
  await select.selectOption("logistic_regression");const fitted=post(page,"/api/projects/training/run");await button(page,"training.run").click();const fit=await fitted;expect(fit.status()).toBe(201);const run=await fit.json();expect(run.task).toBe("binary_classification");expect(run.split.test_status).toBe("LOCKED_NOT_EVALUATED");expect(run.confusion_matrix).not.toBeNull();
  await expect(page.getByTestId("trained-model-name")).toHaveAttribute("data-run-id",run.run_id);
  await page.getByRole("button",{name:"Перейти к анализу",exact:true}).click();await expect(button(page,"final_test.execute")).toBeDisabled();
  const evaluating=post(page,"/api/projects/analyses/evaluations");await button(page,"evaluation.save").click();const evResponse=await evaluating;expect(evResponse.status()).toBe(201);const ev=await evResponse.json();expect(ev.run_id).toBe(run.run_id);await expect(button(page,"final_test.execute")).toBeDisabled();
  const calibrating=post(page,"/api/projects/analyses/calibrations");await button(page,"calibration.fit").click();const calResponse=await calibrating;expect(calResponse.status()).toBe(201);const cal=await calResponse.json();
  const thresholding=post(page,"/api/projects/analyses/thresholds");await button(page,"threshold.select").click();const thresholdResponse=await thresholding;expect(thresholdResponse.status()).toBe(201);const threshold=await thresholdResponse.json();
  const review=post(page,"/api/projects/analyses/selective-policies");await button(page,"selective_policy.create").click();const policyResponse=await review;expect(policyResponse.status()).toBe(201);const policy=await policyResponse.json();
  await expect(button(page,"final_test.execute")).toBeDisabled();await page.locator(".final-test-confirm input").check();
  const finalizing=post(page,"/api/projects/analyses/final-test");await button(page,"final_test.execute").click();const finalResponse=await finalizing;expect(finalResponse.status()).toBe(201);const final=await finalResponse.json();expect(final.run_id).toBe(run.run_id);expect(final.evaluation_id).toBe(ev.evaluation_id);expect(final.threshold_id).toBe(threshold.threshold_id);expect(final.calibration_id).toBe(cal.calibration_id);expect(final.selective_policy_id).toBe(policy.policy_id);
  await expect(page.getByRole("heading",{name:"Результат финального теста сохранён отдельно"})).toBeVisible();await expect(button(page,"threshold.select")).toBeDisabled();await snap(page,"final-test",".final-test-gate");
  await nav(page,"Обучение").click();await expect(button(page,"training.run")).toBeDisabled();expect((await get(page,`${api}/${sid}/integrity`)).status).toBe("PASS");
  dump("ordinary-test",{run,ev,cal,threshold,policy,final});await close(page);expect(forbidden.count).toBe(0);expect(forbidden.authorized).toBe(1);
});

// All methods through the real UI. The first call deliberately loses its
// response AFTER the real server accepts the job; the lookup must find the same ID.
test("PARITY main: ordinary async and Research sync XAI",async({page})=>{
  test.setTimeout(420000);await page.setViewportSize({width:1366,height:768});const forbidden=await guard(page);const result:any[]=[];
  for(const [fixture,methods] of [["ordinary-history",["occlusion","shap","integrated_gradients","gradient_shap"]],["parity-tree",["tree_shap"]]] as const){
    const sid=await open(page,join(work,"projects",fixture));const run=await get(page,`${api}/${sid}/training/latest`);expect(run.model_kind).toBe(fixture==="ordinary-history"?"flat_neuro_fuzzy":"decision_tree");await nav(page,"Доказательства").click();
    const methodSelect=page.getByLabel("Метод объяснения");await expect(methodSelect).toBeEnabled();
    if(fixture==="ordinary-history")await expect(methodSelect.locator('option[value="tree_shap"]')).toHaveCount(0);
    for(const method of methods){
      await methodSelect.selectOption(method);const before=await get(page,`${api}/${sid}/evidence/explanations`);let lost:any=null;
      if(method==="occlusion"){
        let count=0;const routePattern="**"+generationPath;
        await page.route(routePattern,async route=>{if(route.request().method()!=="POST"){await route.continue();return;}count++;const response=await route.fetch();expect(response.status()).toBe(202);lost=await response.json();await route.abort();});
        await expect(button(page,"explanation.generate")).toBeEnabled();await button(page,"explanation.generate").evaluate(el=>{el.dispatchEvent(new MouseEvent("click",{bubbles:true}));el.dispatchEvent(new MouseEvent("click",{bubbles:true}));});
        await expect.poll(()=>lost?.job_id??null).not.toBeNull();expect(count).toBe(1);await page.unroute(routePattern);
      }else{const pending=post(page,generationPath);await button(page,"explanation.generate").click();const response=await pending;expect(response.status()).toBe(202);lost=await response.json();}
      const completed=await savedJob(page,sid,lost.job_id);
      await expect(button(page,"explanation.generate")).toBeEnabled({timeout:120000});
      await expect(page.getByTestId("explanation-attribution-chart").locator(".attribution-chart-row")).toHaveCount(run.feature_columns.length);await expect(button(page,"explanation.check")).toBeEnabled();
      const saved=await get(page,`${api}/${sid}/evidence/explanations/latest`);expect(saved.explanation_id).toBe(completed.output.explanation_id);expect(saved.run_id).toBe(run.run_id);expect(saved.family).toBe(method);expect((await get(page,`${api}/${sid}/evidence/explanations`)).length).toBe(before.length+1);
      const checking=post(page,checkPath);await button(page,"explanation.check").click();const checked=await checking;expect(checked.status()).toBe(202);const checkJob=await savedJob(page,sid,(await checked.json()).job_id);const check=await get(page,`${api}/${sid}/evidence/explanation-checks/${checkJob.output.check_id}`);expect(check.explanation_id).toBe(saved.explanation_id);await expect(page.getByTestId("explanation-check-status")).toHaveAttribute("data-status",/^(PASSED_AVAILABLE_CHECKS|WARNING)$/);
      result.push({fixture,run_id:run.run_id,explanation:saved,check});await snap(page,"xai-"+method,'[data-testid="explanation-attribution-chart"]');
    }
    expect((await get(page,`${api}/${sid}/integrity`)).status).toBe("PASS");await close(page);
  }
  const sid=await open(page,join(work,"projects","research"));await nav(page,"Обучение").click();if(!await page.getByTestId("research-studio").isVisible())await page.getByTestId("research-open").click();const fixture=JSON.parse(readFileSync(join(work,"fixture-before","close-fixture.json"),"utf8"));await page.getByTestId("research-plans").selectOption(fixture.job_id);await page.getByTestId("research-inspect-2:17").click();await page.getByTestId("research-explain-method").selectOption("shap");const p=post(page,"/api/projects/research/explain");await page.getByTestId("research-explain").click();const resp=await p;expect(resp.status()).toBe(200);const research=await resp.json();expect(research.explanation.family).toBe("shap");expect(research.check).not.toBeNull();await expect(page.getByTestId("research-explanation").first()).toBeVisible();await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","LOCKED_NOT_EVALUATED");await snap(page,"research-shap",'[data-testid="research-explanation"]');dump("xai",{ordinary:result,research,job_id:fixture.job_id});await close(page);expect(forbidden.count).toBe(0);
});

test("PARITY reopen: same TEST and explanation IDs without refit",async({page})=>{
  test.setTimeout(180000);const forbidden=await guard(page);let fits=0;page.on("request",r=>{if(r.method()==="POST"&&r.url().endsWith("/training/run"))fits++;});const before=read("ordinary-test");let sid=await open(page,root);await nav(page,"Анализ").click();await expect(page.getByRole("heading",{name:"Результат финального теста сохранён отдельно"})).toBeVisible();expect(await get(page,`${api}/${sid}/analyses/final-test/latest`)).toEqual(before.final);expect(await get(page,`${api}/${sid}/training/runs/${before.run.run_id}`)).toEqual(before.run);await close(page);
  const xai=read("xai");for(const fixture of ["ordinary-history","parity-tree"]){sid=await open(page,join(work,"projects",fixture));await nav(page,"Доказательства").click();await expect(page.getByTestId("explanation-attribution-chart")).toBeVisible();for(const r of xai.ordinary.filter((r:any)=>r.fixture===fixture)){expect(await get(page,`${api}/${sid}/evidence/explanations/${r.explanation.explanation_id}`)).toEqual(r.explanation);expect(await get(page,`${api}/${sid}/evidence/explanation-checks/${r.check.check_id}`)).toEqual(r.check);}await close(page);}
  sid=await open(page,join(work,"projects","research"));await nav(page,"Обучение").click();if(!await page.getByTestId("research-studio").isVisible())await page.getByTestId("research-open").click();await page.getByTestId("research-plans").selectOption(xai.job_id);await page.getByTestId("research-inspect-2:17").click();await expect(page.getByTestId("research-explanation").first()).toBeVisible();const saved=await get(page,`${api}/${sid}/research/plans/${xai.job_id}/cells/2%3A17/explanations`);expect(saved.some((r:any)=>r.explanation.explanation_id===xai.research.explanation.explanation_id&&r.check.check_id===xai.research.check.check_id)).toBe(true);await close(page);expect(fits).toBe(0);expect(forbidden.count).toBe(0);dump("reopen",{final_test_id:before.final.final_test_id,explanations:xai.ordinary.map((r:any)=>r.explanation.explanation_id),fit_requests:fits,test_requests:forbidden.count});
});
