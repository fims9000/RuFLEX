// Native Windows restore acceptance; only disposable synthetic projects.
import {expect, test, type Page} from "@playwright/test";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {join, resolve} from "node:path";
const restoreRun=process.env.RUFLEX_RESTORE_CHECK==="1"?process.env.RUFLEX_PR01_AUTO_DIR:undefined;
const work=resolve(restoreRun??".");
test.skip(!restoreRun, "Requires the isolated restore fixture preparation and native START runner.");
const api="http://127.0.0.1:18010/api/projects";
const evidence=join(work,"evidence"); if(restoreRun)mkdirSync(evidence,{recursive:true});
const matrix=join(work,"projects","restore-matrix");
const dump=(name:string,value:unknown)=>writeFileSync(join(evidence,name+".json"),JSON.stringify(value,null,2));
const read=(name:string)=>JSON.parse(readFileSync(join(evidence,name+".json"),"utf8"));
const nav=(page:Page,name:string)=>page.getByRole("navigation",{name:"Разделы Studio"}).getByRole("button",{name,exact:true});
const button=(page:Page,action:string)=>page.locator(`[data-ruflex-action="${action}"]`);
const post=(page:Page,suffix:string)=>page.waitForResponse(r=>r.url().endsWith(suffix)&&r.request().method()==="POST");
async function get(page:Page,url:string){const r=await page.request.get(url);expect(r.status(),url).toBe(200);return r.json();}
async function snap(page:Page,name:string,selector:string){await page.locator(selector).first().scrollIntoViewIfNeeded();await page.screenshot({path:join(evidence,name+".png"),animations:"disabled"});}
async function open(page:Page,path:string){await page.goto("/");await page.getByLabel("Папка проекта").fill(path);const pending=post(page,"/api/projects/open");await button(page,"project.open").click();const r=await pending;expect(r.status()).toBe(200);return (await r.json()).session_id as string;}
async function close(page:Page){await page.getByRole("button",{name:"Закрыть",exact:true}).click();await expect(button(page,"project.create")).toBeEnabled();}
let base:any;
test.beforeAll(()=>{base=read("matrix-before");});
const gen="/api/projects/evidence/explanation-jobs", checkPath="/api/projects/evidence/explanation-check-jobs";
const jobUrl=(sid:string,id:string)=>`${api}/${sid}/evidence/explanation-jobs/${id}`;
async function settled(page:Page,sid:string,id:string){
  const states:string[]=[];let saved:any;
  await expect.poll(async()=>{saved=await get(page,jobUrl(sid,id));states.push(saved.status);return saved.status;},{timeout:120000}).toMatch(/^(succeeded|failed|cancelled)$/);
  expect(saved.status,JSON.stringify(saved)).toBe("succeeded");return {saved,states};
}
async function showSaved(page:Page,id:string){
  const job=page.getByTestId("explanation-job");await expect(job).toHaveAttribute("data-job-id",id,{timeout:60000});
  const resume=page.getByRole("button",{name:/^(Проверить состояние задачи|Открыть сохранённый результат)$/});
  if(await resume.isVisible() && await resume.isEnabled())await resume.click();
  await expect(job).toHaveAttribute("data-state","succeeded",{timeout:120000});
  await expect(button(page,"explanation.generate")).toBeEnabled({timeout:120000});
}
async function research(page:Page,path:string){const sid=await open(page,path);await nav(page,"Обучение").click();if(!await page.getByTestId("research-studio").isVisible())await page.getByTestId("research-open").click();await page.getByTestId("research-plans").selectOption(base.experiment_id);return sid;}
async function noNewTest(page:Page){let count=0;await page.route(/\/api\/projects\/(?:research|analyses)\/final-test$/,async r=>{if(r.request().method()==="POST"){count++;await r.abort();}else await r.continue();});return ()=>count;}
async function syncCompare(page:Page,path:string,asyncResult:any,request:any){
  const op=await page.request.post(`${api}/open`,{data:{path}});expect(op.status()).toBe(200);const sid=(await op.json()).session_id;
  const r=await page.request.post(`${api}/evidence/explanations`,{data:{session_id:sid,...request}});expect(r.status(),await r.text()).toBe(201);const sync=await r.json();
  for(const key of ["run_id","model_artifact_sha256","sample","family","method","output_space","reference_identity","sample_identity"])expect(sync[key]).toEqual(asyncResult[key]);
  const near=(a:number,b:number,t:number)=>Math.abs(a-b)<=Math.max(t,t*Math.max(Math.abs(a),Math.abs(b)));
  expect(near(sync.prediction,asyncResult.prediction,1e-7)).toBe(true);
  const ref=new Map<string,number>(sync.attributions.map((a:any)=>[a.feature,a.attribution]));const deltas=asyncResult.attributions.map((a:any)=>{expect(ref.has(a.feature)).toBe(true);expect(near(a.attribution,ref.get(a.feature)!,1e-8)).toBe(true);return Math.abs(a.attribution-ref.get(a.feature)!);});
  return {sync_id:sync.explanation_id,prediction_abs_delta:Math.abs(sync.prediction-asyncResult.prediction),attribution_max_abs_delta:Math.max(...deltas)};
}
test("RESTORE main: real async XAI generation and checks",async({page})=>{
  test.setTimeout(420000);const forbidden=await noNewTest(page);const result:any[]=[];
  for(const [fixture,methods] of [["ordinary-history",["occlusion","shap","integrated_gradients","gradient_shap"]],["stability",["tree_shap"]]] as const){
    const sid=await open(page,join(work,"projects",fixture));const run=await get(page,`${api}/${sid}/training/latest`);expect(run.model_kind).toBe(fixture==="ordinary-history"?"flat_neuro_fuzzy":"decision_tree");await nav(page,"Доказательства").click();
    const selector=page.getByLabel("Метод объяснения");await expect(selector).toBeEnabled();if(fixture==="ordinary-history")await expect(selector.locator('option[value="tree_shap"]')).toHaveCount(0);
    for(const method of methods){
      await selector.selectOption(method);await expect(button(page,"explanation.generate")).toBeEnabled();
      const before=await get(page,`${api}/${sid}/evidence/explanation-jobs`);let started:any=null;let posts=0;let navStatus:string|null=null;
      if(method==="occlusion"){
        const pattern="**"+gen;await page.route(pattern,async route=>{if(route.request().method()!=="POST"){await route.continue();return;}posts++;const r=await route.fetch();expect(r.status()).toBe(202);started=await r.json();await route.abort();});
        await button(page,"explanation.generate").evaluate(el=>{el.dispatchEvent(new MouseEvent("click",{bubbles:true}));el.dispatchEvent(new MouseEvent("click",{bubbles:true}));});
        await expect.poll(()=>started?.job_id??null).not.toBeNull();await expect(page.getByTestId("explanation-job")).toHaveAttribute("data-job-id",started.job_id,{timeout:60000});expect(posts).toBe(1);await page.unroute(pattern);
      }else{
        const response=post(page,gen);await button(page,"explanation.generate").click();const r=await response;expect(r.status()).toBe(202);started=await r.json();
        if(method==="shap"){
          navStatus=(await get(page,jobUrl(sid,started.job_id))).status;
          await nav(page,"Данные").click();await nav(page,"Доказательства").click();
        }
      }
      const generation=await settled(page,sid,started.job_id);await showSaved(page,started.job_id);
      const expl=await get(page,`${api}/${sid}/evidence/explanations/${generation.saved.output.explanation_id}`);expect(expl.run_id).toBe(run.run_id);expect(expl.family).toBe(method);expect(expl.sample).toEqual(generation.saved.request.sample);
      await expect(page.getByTestId("explanation-attribution-chart")).toHaveAttribute("data-explanation-id",expl.explanation_id);await expect(page.getByTestId("explanation-attribution-chart").locator(".attribution-chart-row")).toHaveCount(run.feature_columns.length);await expect(button(page,"explanation.check")).toBeEnabled();
      const cp=post(page,checkPath);await button(page,"explanation.check").click();const cr=await cp;expect(cr.status()).toBe(202);const cjob=await cr.json();const checked=await settled(page,sid,cjob.job_id);await showSaved(page,cjob.job_id);
      const check=await get(page,`${api}/${sid}/evidence/explanation-checks/${checked.saved.output.check_id}`);expect(check.explanation_id).toBe(expl.explanation_id);expect(check.status).toMatch(/^(PASSED_AVAILABLE_CHECKS|WARNING)$/);await expect(page.getByTestId("explanation-check-status")).toHaveAttribute("data-check-id",check.check_id);await expect(page.getByTestId("explanation-check-status")).toHaveAttribute("data-status",check.status);
      const jobs=await get(page,`${api}/${sid}/evidence/explanation-jobs`);expect(jobs.filter((j:any)=>!before.some((b:any)=>b.job_id===j.job_id)).map((j:any)=>j.job_id).sort()).toEqual([started.job_id,cjob.job_id].sort());
      const delta=await syncCompare(page,join(work,"projects","sync-"+fixture),expl,generation.saved.request);
      result.push({fixture,method,generation,checked,explanation:expl,check,delta,navStatus,lost_response:method==="occlusion",post_count:method==="occlusion"?posts:null});dump("async-xai",result);await snap(page,"async-"+method,'[data-testid="explanation-attribution-chart"]');
    }
    expect((await get(page,`${api}/${sid}/integrity`)).status).toBe("PASS");await close(page);
  }
  expect(result).toHaveLength(5);expect(forbidden()).toBe(0);
});
test("RESTORE main: one fresh frozen Research TEST",async({page})=>{
  test.setTimeout(180000);let finalPosts=0;page.on("request",r=>{if(r.method()==="POST"&&r.url().endsWith("/final-test"))finalPosts++;});
  const sid=await research(page,matrix);const url=`${api}/${sid}/research/plans/${base.experiment_id}`;
  await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","LOCKED_NOT_EVALUATED");expect((await get(page,url)).cells).toEqual(base.view.cells);
  const b=page.getByTestId("research-final-test");await expect(b).toBeDisabled();await page.getByTestId("research-confirm-test").check();await expect(b).toBeEnabled();const pp=post(page,"/api/projects/research/final-test");await b.click();const response=await pp;expect(response.status()).toBe(202);expect((await response.json()).job_id).toBe(base.experiment_id);
  await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","USED",{timeout:120000});await expect.poll(async()=>(await get(page,url)).active).toBe(false);const view=await get(page,url);expect(view.cells).toHaveLength(3);for(const [i,c] of view.cells.entries()){expect(c.run_id).toBe(base.view.cells[i].run_id);expect(c.evaluation_id).toBe(base.view.cells[i].evaluation_id);expect(c.final_test_id).toBeTruthy();expect(c.test_metrics).not.toBeNull();}expect(new Set(view.cells.map((c:any)=>c.final_test_id)).size).toBe(3);expect(finalPosts).toBe(1);expect((await get(page,`${api}/${sid}/integrity`)).status).toBe("PASS");dump("research-final",view);await snap(page,"research-final",'[data-testid="research-test-state"]');await close(page);
});
test("RESTORE reopen: exact saved jobs, checks and matrix",async({page})=>{
  test.setTimeout(180000);const forbidden=await noNewTest(page);let writes=0;page.on("request",r=>{if(r.method()==="POST"&&[gen,checkPath,"/api/projects/training/run","/api/projects/research/start"].some(s=>r.url().endsWith(s)))writes++;});const results=read("async-xai");
  for(const fixture of ["ordinary-history","stability"]){const sid=await open(page,join(work,"projects",fixture));await nav(page,"Доказательства").click();await expect(page.getByTestId("explanation-attribution-chart")).toBeVisible();for(const r of results.filter((r:any)=>r.fixture===fixture)){expect(await get(page,jobUrl(sid,r.generation.saved.job_id))).toEqual(r.generation.saved);expect(await get(page,jobUrl(sid,r.checked.saved.job_id))).toEqual(r.checked.saved);expect(await get(page,`${api}/${sid}/evidence/explanations/${r.explanation.explanation_id}`)).toEqual(r.explanation);expect(await get(page,`${api}/${sid}/evidence/explanation-checks/${r.check.check_id}`)).toEqual(r.check);}await expect(page.getByTestId("explanation-check-status")).toBeVisible();await close(page);}
  const sid=await research(page,matrix);await expect(page.getByTestId("research-test-state")).toHaveAttribute("data-state","USED");expect((await get(page,`${api}/${sid}/research/plans/${base.experiment_id}`)).cells).toEqual(read("research-final").cells);await expect(page.getByTestId("research-final-test")).toHaveCount(0);const dl=page.waitForEvent("download");await page.getByTestId("research-export").click();await (await dl).saveAs(join(evidence,"research-report.zip"));await close(page);expect(writes).toBe(0);expect(forbidden()).toBe(0);dump("reopen",{new_calculations:writes,final_test_posts:forbidden(),jobs:results.length*2,finals:read("research-final").cells.map((c:any)=>c.final_test_id)});
});
