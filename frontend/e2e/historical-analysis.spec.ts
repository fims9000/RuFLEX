import { expect, test } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";

// Actual Studio + native backend, not mocked. Disposable generated inputs only.
for (const classification of [false, true]) {
  test(`TRAIN statistics and historical ${classification ? "classification" : "regression"} plots, TEST stays locked`, async ({page}, testInfo) => {
    test.setTimeout(120_000);
    const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
    const label = (en:string, russian:string) => ru ? russian : en;
    const root=join(tmpdir(),`ruflex-analysis-${Date.now()}-${Math.random().toString(16).slice(2)}`);
    const csv=["x,z,target",...Array.from({length:100},(_,i)=>`${i},${2*i},${classification?i%2:3*i+1}`)].join("\n");
    const forbidden:string[]=[];let fitted=false;
    page.on("request",r=>{if(fitted&&r.method()==="POST"&&/\/training\/run|\/final-test|\/research\/final|\/dataset\/(confirm|import)$/.test(r.url()))forbidden.push(r.url());});
    const post=(path:string)=>page.waitForResponse(r=>r.url().endsWith(path)&&r.request().method()==="POST");
    const nav=async(en:string,rus:string)=>{const n=page.getByRole("navigation",{name:label("Workbench navigation","Разделы Studio")});if(ru)await n.getByRole("button",{name:rus,exact:true}).click();else await n.getByTitle(en,{exact:true}).click();};
    await page.goto("/");
    await page.getByLabel(label("Project path","Папка проекта")).fill(root);
    await page.getByLabel(label("Project name","Название проекта")).fill("Historical analysis route");
    await page.getByRole("button",{name:label("Create project","Создать проект"),exact:true}).click();
    await nav("DATA","Данные");
    await page.getByLabel(label("CSV data","Данные CSV")).fill(csv);
    await page.getByLabel(label("Task","Задача"),{exact:true}).selectOption(classification?"binary_classification":"regression");
    await page.getByLabel(label("Target","Целевой столбец"),{exact:true}).fill("target");
    await page.getByLabel(label("ID columns","Столбцы ID"),{exact:true}).fill("");
    await page.locator('[data-ruflex-action="dataset.inspect"]').click();
    const confirmation=post("/api/projects/dataset/confirm");await page.locator('[data-ruflex-action="dataset.confirm"]').click();expect((await confirmation).status()).toBe(200);
    await nav("STUDIES","Обучение");await page.getByLabel(label("Training model","Модель для обучения")).selectOption(classification?"logistic_regression":"linear_regression");
    const fit=post("/api/projects/training/run");await page.locator('[data-ruflex-action="training.run"]').click();const response=await fit;expect(response.status(),await response.text()).toBe(201);const run=await response.json();expect(run.split.test_status).toBe("LOCKED_NOT_EVALUATED");fitted=true;
    await nav("DATA","Данные");const stats=page.getByTestId("train-dataset-statistics");await stats.locator("summary").first().click();
    await stats.getByLabel(label("Saved TRAIN source","Сохранённый источник TRAIN")).selectOption(`run_id:${run.run_id}`);
    const data=page.waitForResponse(r=>r.url().includes("/dataset/statistics?")&&r.request().method()==="GET");await stats.locator('[data-ruflex-action="dataset.statistics.read"]').click();const statsResponse=await data;expect(statsResponse.status(),await statsResponse.text()).toBe(200);const record=await statsResponse.json();
    expect(record.scope).toBe("TRAIN");expect(record.row_count).toBe(run.split.train_count);expect(record.run_id).toBe(run.run_id);expect(record.numeric_columns).toEqual(["x","z"]);expect(record.correlation[0][1]).toBeCloseTo(1,10);expect(record.pair_counts[0][1]).toBe(run.split.train_count);
    await expect(stats.getByTestId("train-statistics-result")).toHaveAttribute("data-source",run.run_id);await expect(stats.getByTestId("train-correlation-matrix")).toBeVisible();await expect(stats.getByTestId("train-feature-statistics").locator("tbody tr")).toHaveCount(2);
    await testInfo.attach("train-stats",{body:JSON.stringify(record,null,2),contentType:"application/json"});await testInfo.attach("train-stats-ui",{body:await stats.screenshot(),contentType:"image/png"});
    await nav("ANALYSES","Анализ");
    const evaluationSave=post("/api/projects/analyses/evaluations");await page.locator('[data-ruflex-action="evaluation.save"]').click();const evResponse=await evaluationSave;expect(evResponse.status(),await evResponse.text()).toBe(201);const evaluation=await evResponse.json();expect(evaluation.split).toBe("validation");expect(evaluation.test_status).toBe("LOCKED_NOT_EVALUATED");
    if(classification){expect(evaluation.roc_curve.length).toBeGreaterThan(1);expect(evaluation.precision_recall_curve.length).toBeGreaterThan(1);await expect(page.getByLabel(label("Validation ROC curve · raw model", "ROC на валидации · исходная модель")).locator("svg")).toBeVisible();}
    const view=page.getByTestId("historical-result-plots").filter({hasText:`VALIDATION · ${run.model_kind} · ${run.run_id}`});await view.locator("summary").first().click();
    const picker=view.getByLabel(label("Result plot","График результата"));
    for(const p of classification?["index","classes"]:["index","hexbin","histogram","box","residual"]){await picker.selectOption(p);await expect(view.locator(".chart-canvas svg")).toBeVisible();await testInfo.attach(`validation-${p}`,{body:await view.screenshot(),contentType:"image/png"});}
    // An explicitly new external sample, labels optional; exercise all newly restored charts.
    const workspace=page.getByTestId("external-prediction-workspace");await workspace.locator("summary").first().click();await workspace.getByLabel(label("External prediction model","Модель для внешнего прогноза")).selectOption(run.run_id);
    const external=classification?"x,z,target\n101,202,0\n102,204,1\n103,206,0\n104,208,1\n":"x,z,target\n101,202,304\n102,204,307\n103,206,310\n104,208,314\n";
    await workspace.getByLabel(label("External data file","Файл внешних данных")).setInputFiles({name:"labelled.csv",mimeType:"text/csv",buffer:Buffer.from(external)});await workspace.getByRole("checkbox").check();
    const ext=post("/api/projects/external-predictions");await workspace.locator('[data-ruflex-action="external_prediction.run"]').click();const extResponse=await ext;expect(extResponse.status(),await extResponse.text()).toBe(201);const extRecord=await extResponse.json();expect(extRecord.result.labelled_count).toBe(4);
    const extView=workspace.getByTestId("historical-result-plots");await extView.locator("summary").first().click();await expect(extView.getByTestId("result-plot-source")).toContainText(run.run_id);await expect(extView.getByTestId("result-plot-source")).toContainText("labelled.csv");
    for(const p of classification?["index","classes","confusion","roc","pr"]:["index","xy","hexbin","histogram","box","residual"]){await extView.getByLabel(label("Result plot","График результата")).selectOption(p);await expect(extView.locator(".chart-canvas svg")).toBeVisible();await testInfo.attach(`external-${p}`,{body:await extView.screenshot(),contentType:"image/png"});}
    await testInfo.attach("external-saved",{body:JSON.stringify(extRecord,null,2),contentType:"application/json"});expect(forbidden).toEqual([]);
  });
}
