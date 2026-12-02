import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openTrainingSettings } from "./helpers/trainingSettings";

for (const task of ["regression","binary_classification"] as const) {
  test(`native Sigmoid Flat ${task}: training, saved parameters, rules, reopen, external`, async ({page},info)=>{
    test.setTimeout(120_000);
    const ru=process.env.VITE_RUFLEX_UI_LANG==="ru";
    const l=(en:string,rus:string)=>ru?rus:en;
    const root=join(tmpdir(),`ruflex-sigmoid-${task}-${Date.now()}-${Math.random().toString(16).slice(2)}`);
    const csv=["x,z,target",...Array.from({length:96},(_,i)=>{const x=((i*13)%47-23)/10,z=((i*7)%31-15)/10;return `${x},${z},${task==="regression"?.8*Math.tanh(x)+.3*z+.1*x*z:Number(x+.5*z>0)}`;})].join("\n");
    const responseFor=(path:string,method="POST")=>page.waitForResponse(r=>r.url().endsWith(path)&&r.request().method()===method);
    const nav=async(en:string,rus:string)=>{const n=page.getByRole("navigation",{name:l("Workbench navigation","Разделы Studio")});if(ru)await n.getByRole("button",{name:rus,exact:true}).click();else await n.getByTitle(en,{exact:true}).click();};
    await page.goto("/");await page.getByLabel(l("Project path","Папка проекта")).fill(root);await page.getByLabel(l("Project name","Название проекта")).fill("Synthetic Sigmoid Flat");
    await page.getByRole("button",{name:l("Create project","Создать проект"),exact:true}).click();await nav("DATA","Данные");
    await page.getByLabel(l("CSV data","Данные CSV")).fill(csv);await page.getByLabel(l("Task","Задача"),{exact:true}).selectOption(task);await page.getByLabel(l("Target","Целевой столбец"),{exact:true}).fill("target");await page.getByLabel(l("ID columns","Столбцы ID"),{exact:true}).fill("");
    await page.locator('[data-ruflex-action="dataset.inspect"]').click();const confirmed=responseFor("/api/projects/dataset/confirm");await page.locator('[data-ruflex-action="dataset.confirm"]').click();expect((await confirmed).status()).toBe(200);
    await nav("STUDIES","Обучение");await page.getByLabel(l("Training model","Модель для обучения")).selectOption("flat_neuro_fuzzy");await openTrainingSettings(page);
    const mf=page.getByTestId("training-membership-kind");await expect(mf).toHaveValue("gaussian");await mf.selectOption("sigmoid");
    const fitted=responseFor("/api/projects/training/run");await page.locator('[data-ruflex-action="training.run"]').click();const fit=await fitted;expect(fit.status(),await fit.text()).toBe(201);const run=await fit.json();expect(run.declared_training_config.parameters.membership_kind).toBe("sigmoid");expect(run.model_spec.membership_kind).toBe("sigmoid");expect(run.split.test_status).toBe("LOCKED_NOT_EVALUATED");
    async function inspect(){const pending=responseFor(`/training/runs/${run.run_id}/fnf`,"GET");await page.locator('[data-ruflex-action="training.fnf.inspect"]').click();const res=await pending;expect(res.status(),await res.text()).toBe(200);const s=await res.json();expect(s.run_id).toBe(run.run_id);expect(s.trained_config).toEqual(run.model_spec.trained_config);await expect(page.getByTestId("training-fnf-inspector").getByTestId("research-fnf-structure")).toBeVisible();const download=page.waitForEvent("download");await page.locator('[data-ruflex-action="training.rules.download"]').click();const d=await download;const txt=readFileSync((await d.path())!,"utf8");expect(txt).toContain("SigmoidMembership");expect(txt).toContain("mu(x)");expect(txt).toContain(run.model_artifact_sha256);for(const layer of s.layers)for(const v of layer.variables)for(const [j,a] of v.slopes.entries())expect(txt).toContain(`c=${v.centers[j]}, a=${a}`);return s;}
    const structure=await inspect();await info.attach("sigmoid-trained-structure",{body:JSON.stringify(structure),contentType:"application/json"});
    const unwanted:string[]=[];page.on("request",r=>{if(r.method()==="POST"&&/\/training\/run|\/final-test/.test(r.url()))unwanted.push(r.url());});
    await page.getByRole("button",{name:l("Close","Закрыть"),exact:true}).click();await page.getByLabel(l("Project path","Папка проекта")).fill(root);await page.getByRole("button",{name:l("Open project","Открыть проект"),exact:true}).click();await nav("STUDIES","Обучение");await expect(page.getByTestId("trained-model-name")).toHaveAttribute("data-run-id",run.run_id);expect(await inspect()).toEqual(structure);
    await nav("ANALYSES","Анализ");const workspace=page.getByTestId("external-prediction-workspace");await workspace.locator("summary").first().click();await workspace.getByLabel(l("External prediction model","Модель для внешнего прогноза")).selectOption(run.run_id);await workspace.getByLabel(l("External data file","Файл внешних данных")).setInputFiles({name:"new.csv",mimeType:"text/csv",buffer:Buffer.from("x,z\n.2,-.4\n-.7,.8\n")});await workspace.getByRole("checkbox").check();const p=responseFor("/api/projects/external-predictions");await workspace.locator('[data-ruflex-action="external_prediction.run"]').click();const r=await p;expect(r.status(),await r.text()).toBe(201);expect((await r.json()).result.run_id).toBe(run.run_id);await expect(workspace.getByTestId("external-prediction-result")).toHaveAttribute("data-run-id",run.run_id);expect(unwanted).toEqual([]);
  });
}
