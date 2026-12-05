import {expect, test} from "@playwright/test";
import {createHash} from "node:crypto";
import {mkdirSync, readFileSync, writeFileSync} from "node:fs";
import {dirname, join, resolve} from "node:path";
import type {ExpertBatch, ExpertHistory, ExpertRevision, NativePreview, ProductJob} from "../src/api";

const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const tr = (en: string, russian: string) => ru ? russian : en;

for (const theme of ["light","dark"] as const) {
  test(`native edit demo with exact recovery and warm-start / ${theme}`, async ({page}, info) => {
    test.setTimeout(150_000);
    const prefix = process.env.RUFLEX_NATIVE_EDIT_DEMO_OUTPUT;
    const output = prefix ? resolve(prefix + "-" + theme) : info.outputPath("native-edit-demo");
    mkdirSync(dirname(output), {recursive:true});
    mkdirSync(output); // Exclusive. Preserve all previous demonstrations.
    const root = join(output, "project");
    const write = (name: string, data: unknown) => writeFileSync(join(output,name),JSON.stringify(data,null,2)+"\n",{flag:"wx"});
    const api = "http://127.0.0.1:8010/api/projects";
    async function post(suffix: string, data: object) {
      const response = await page.request.post(api+suffix,{data});
      expect(response.ok(),await response.text()).toBeTruthy();
      return response.status() === 204 ? undefined : response.json();
    }
    async function get(suffix: string) {
      const response = await page.request.get(api+suffix);
      expect(response.ok(),await response.text()).toBeTruthy();
      return response.json();
    }
    const csv = "x,z,target\n" + Array.from({length:48},(_,i) => [i/16,i%4,(i/16+2*(i%4))/2].join(",")).join("\n")+"\n";
    writeFileSync(join(output,"regression.csv"),csv,{flag:"wx"});
    const project = await post("",{path:root,name:"Синтетическая регрессия · правка параметров"});
    let session = project.session_id;
    await post("/dataset/confirm",{session_id:session,csv_text:csv,task:"regression",target:"target"});
    const run = await post("/training/run",{session_id:session,model_kind:"flat_neuro_fuzzy",max_epochs:2,seed:42});
    const base = () => `/${session}/training/${run.run_id}/expert-rules`;
    const bounded: ExpertRevision = await post(base(),{parent_revision_id:null,
      rules:[{feature:"x",operator:">",threshold:2,bound:"lower",value:3}]});
    await post("/close",{session_id:session});
    await page.addInitScript(t => localStorage.setItem("ruflex.theme",t),theme);
    await page.goto("/");
    const panel = page.getByTestId("strict-expert-rules"), ed = page.getByTestId("native-parameter-editor");
    const action = (name: string) => panel.locator(`[data-ruflex-action="expert_rules.${name}"]`);
    const native = (name: string) => ed.locator(`[data-ruflex-action="native_edit.${name}"]`);
    const version = action("select_revision");
    async function open(ro: boolean) {
      await page.getByLabel(tr("Project path","Папка проекта")).fill(root);
      await page.getByLabel(tr("Read-only","Только чтение"),{exact:true}).setChecked(ro);
      const opened = page.waitForResponse(r => r.url()===api+"/open" && r.request().method()==="POST");
      await page.getByRole("button",{name:tr("Open project","Открыть проект"),exact:true}).click();
      const data = await (await opened).json();
      expect(data).toMatchObject({project_id:project.project_id,read_only:ro});
      session = data.session_id;
      const nav = page.getByRole("navigation",{name:tr("Workbench navigation","Разделы Studio")});
      await (ru ? nav.getByRole("button",{name:"Доказательства",exact:true}) : nav.getByTitle("EVIDENCE")).click();
      await expect(version).toBeEnabled();
    }
    const close = () => page.getByRole("button",{name:tr("Close","Закрыть"),exact:true}).click();
    await open(false);
    await page.setViewportSize({width:900,height:900});
    if (await page.getByRole("button",{name:tr("Hide properties","Скрыть свойства"),exact:true}).isVisible()) await page.getByRole("button",{name:tr("Hide properties","Скрыть свойства"),exact:true}).click();
    await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme",theme);
    const pair=panel.getByTestId("expert-revision-comparison");
    await pair.locator("summary").first().click();
    await action("compare_baseline").selectOption(bounded.revision_id);
    await action("compare_candidate").selectOption(bounded.revision_id);
    await version.selectOption(bounded.revision_id);
    await native("open").click();
    const opts = native("tensor").locator("option");
    await native("tensor").selectOption((await opts.filter({hasText:"decision_layer.rule_bias"}).getAttribute("value"))!);
    await native("value").fill("0.1");
    await native("add").click();
    await native("preview").click();
    await expect(native("nearest")).toBeVisible();
    await expect(ed).toContainText("0.100000001490116119384765625");
    await native("nearest").click();
    await expect(native("commit")).toHaveCount(0);
    const checkedDraft = page.waitForResponse(r => r.url().endsWith("/native-parameters/preview"));
    await native("preview").click();
    const preview: NativePreview = await (await checkedDraft).json();
    expect(preview.changes[0].raw_after.bits).toBe("3dcccccd");
    expect(preview.bounds).toEqual(bounded.rules);
    write("preview.json",preview);
    await expect(native("commit")).toBeEnabled();
    expect(await ed.evaluate(el => el.scrollWidth <= el.clientWidth + 1)).toBe(true);
    await ed.screenshot({path:join(output,"01-preview-"+theme+".png")});

    const submissions: object[] = [];
    let child!: ExpertRevision;
    let resume!: () => void;
    const release = new Promise<void>(done => {resume=done;});
    await page.route("**/native-parameters/commit",async route => {
      submissions.push(route.request().postDataJSON());
      const response=await route.fetch();
      expect(response.status(),await response.text()).toBe(201);
      child=await response.json();
      if (submissions.length===1) await route.abort("failed"); // Server has published. Lose just this response.
      else {await release; await route.fulfill({response});}
    });
    await native("commit").evaluate(button => {(button as HTMLButtonElement).click();(button as HTMLButtonElement).click();});
    const retry=page.getByRole("button",{name:tr("Recover exact request","Восстановить тот же запрос")});
    await expect(retry).toBeEnabled();
    expect(submissions).toHaveLength(1);
    await retry.click();
    await expect.poll(() => submissions.length).toBe(2);
    // Change the selected parent and start a fresh draft while the successful retry is in flight.
    await version.selectOption("");
    await native("open").click();
    await native("value").fill("-0.375");
    resume();
    await expect(panel.getByTestId("native-saved-notice")).toBeVisible();
    expect(submissions[1]).toEqual(submissions[0]);
    expect(child).toMatchObject({kind:"native_parameter_edit",schema_version:3,parent_revision_id:bounded.revision_id,rules:bounded.rules});
    await expect(version).toHaveValue("");
    await expect(native("value")).toHaveValue("-0.375");
    await expect(action("compare_baseline")).toHaveValue(bounded.revision_id);
    await expect(action("compare_candidate")).toHaveValue(bounded.revision_id);
    await expect(version.locator("option")).toHaveCount(3);
    await page.unroute("**/native-parameters/commit");
    write("commit-request.json",submissions[0]); write("edited-revision.json",child);
    await version.selectOption(child.revision_id);
    await expect(panel.getByTestId("native-saved-changes")).toContainText("0.100000001490116119384765625");
    await panel.getByTestId("native-saved-changes").screenshot({path:join(output,"02-saved-"+theme+".png")});
    async function validation(revision: ExpertRevision) {
      const response=page.waitForResponse(r=>r.url()===api+base()+"/validation");
      await action("validation").click();
      const http=await response;
      expect(http.status(),await http.text()).toBe(201);
      const batch: ExpertBatch=await http.json();
      expect(batch).toMatchObject({revision_id:revision.revision_id,model_sha256:revision.model_sha256,kind:"validation"});
      return batch;
    }
    const first=await validation(child);
    const prediction=await post(base()+"/inference",{revision_id:child.revision_id,inputs:{x:2.5,z:2}});
    expect(prediction.model_sha256).toBe(child.model_sha256);
    await action("fine_tune_epochs").fill("2");
    await action("fine_tune_learning_rate").fill("0.003");
    const started=page.waitForResponse(r=>r.url()===api+base()+"/jobs");
    await action("fine_tune").click();
    const jobId=(await (await started).json()).job_id;
    await expect(action("fine_tune")).toBeEnabled({timeout:45_000});
    const job: ProductJob=await get(base()+"/jobs/"+jobId);
    expect(job).toMatchObject({status:"succeeded",request:{revision_id:child.revision_id,epochs:2,config:{learning_rate:0.003}}});
    const history: ExpertHistory=await get(base());
    const trained=history.revisions.find(v=>v.revision_id===job.output.revision_id)!;
    expect(trained).toMatchObject({parent_revision_id:child.revision_id,rules:child.rules,split_identity:child.split_identity});
    await expect(version).toHaveValue(trained.revision_id);
    await panel.getByTestId("expert-job-progress").screenshot({path:join(output,"03-warm-start-"+theme+".png")});
    const last=await validation(trained);
    expect(last.case_ids).toEqual(first.case_ids);
    await action("compare_baseline").selectOption(child.revision_id);
    await action("compare_candidate").selectOption(trained.revision_id);
    const compared=page.waitForResponse(r=>r.url().startsWith(api+base()+"/compare?"));
    await action("compare_versions").click();
    const comparison=await (await compared).json();
    expect(comparison).toMatchObject({baseline:{model_sha256:child.model_sha256},candidate:{model_sha256:trained.model_sha256},
      mandatory_bounds:{added:[],removed:[],modified:[]}});
    expect(comparison.native_changes.length).toBeGreaterThan(0);
    await expect(pair.getByTestId("expert-revision-comparison-result")).toBeVisible();
    await pair.getByTestId("expert-revision-comparison-result").screenshot({path:join(output,"04-comparison-"+theme+".png")});
    const download=page.waitForEvent("download");
    await action("package_export").click();
    const archive=join(output,"edited-then-trained.zip");
    await (await download).saveAs(archive);
    const verification=page.waitForResponse(r=>r.url().endsWith("/expert-rules/verify-package"));
    await action("package_verify").setInputFiles(archive);
    const report=await (await verification).json();
    expect(report).toMatchObject({valid:true,revision_id:trained.revision_id,revisions:3,authenticity_verified:false});
    await close();
    await open(true);
    const navigation = page.getByRole("navigation", {name:tr("Workbench navigation","Разделы Studio")});
    await (ru ? navigation.getByRole("button", {name:"Проект", exact:true}) : navigation.getByTitle("PROJECT")).click();
    await page.getByTestId("lineage-object-list").locator(`[data-lineage-object-id="${child.revision_id}"]`).click();
    await expect(version).toHaveValue(child.revision_id);
    await native("open").click();
    await native("value").fill("0.25");
    await native("add").click(); await native("preview").click();
    await expect(native("commit")).toBeDisabled();
    await expect(action("fine_tune")).toBeDisabled();
    const integrity=await get("/"+session+"/integrity");
    expect(integrity.status).toBe("PASS");
    const reopened=await get(base()+"/compare?baseline_id="+child.revision_id+"&candidate_id="+trained.revision_id);
    expect(reopened).toEqual(comparison);
    await close();
    write("validation-edited.json",first);write("validation-trained.json",last);write("prediction.json",prediction);
    write("job.json",job);write("comparison.json",comparison);write("integrity.json",integrity);
    write("receipt.json",{synthetic:true,project_id:project.project_id,run_id:run.run_id,source_model_sha256:run.model_artifact_sha256,
      bounds_revision_id:bounded.revision_id,edit_revision_id:child.revision_id,edit_model_sha256:child.model_sha256,
      audit:child.audit,warm_start_revision_id:trained.revision_id,warm_start_model_sha256:trained.model_sha256,
      validation_rows:first.case_ids.length,edit_validation:first.final_metrics,warm_start_validation:last.final_metrics,
      test_status:run.split.test_status,package_sha256:createHash("sha256").update(readFileSync(archive)).digest("hex"),
      integrity:integrity.status,export_report:report});
    expect(run.split.test_status).toBe("LOCKED_NOT_EVALUATED");
  });
}
