import {expect, test} from "@playwright/test";
import {mkdirSync, writeFileSync} from "node:fs";
import {dirname, join, resolve} from "node:path";

for (const theme of ["light","dark"] as const) {
  for (const review of [false, true]) test(review ? `pending initialization survives context changes (${theme})` : `Gaussian initialization → exact first fit (${theme})`, async ({page}, info) => {
    test.setTimeout(120_000);
    page.setDefaultTimeout(12_000);
    const prefix = process.env.RUFLEX_NATIVE_INIT_DEMO_OUTPUT;
    const output = prefix ? resolve(prefix + (review ? "-recovery-" : "-") + theme) : info.outputPath("native-init");
    mkdirSync(dirname(output),{recursive:true});
    mkdirSync(output);
    const path = join(output,"project");
    const save = (name: string, value: unknown) => writeFileSync(join(output,name), JSON.stringify(value,null,2)+"\n",{flag:"wx"});
    const base = "http://127.0.0.1:8010/api/projects";
    const post = async (suffix: string,data:object) => {
      const response = await page.request.post(base+suffix,{data});
      expect(response.ok(),await response.text()).toBeTruthy();
      return response.status()===204 ? undefined : response.json();
    };
    const {session_id: first} = await post("",{path,name:`Инициализация Гаусса · ${theme}`});
    const csv = "x,z,target\n"+Array.from({length:48},(_,i)=>[i/16,i%4,(i/16+2*(i%4))/2].join(",")).join("\n")+"\n";
    writeFileSync(join(output,"input.csv"),csv,{flag:"wx"});
    await post("/dataset/confirm",{session_id:first,csv_text:csv,target:"target",task:"regression"});
    const split = await post("/dataset/splits",{session_id:first,family:"RANDOM",split_seed:42,
      validation_fraction:.2,test_fraction:.2});
    await post("/close",{session_id:first});
    await page.addInitScript(value=>localStorage.setItem("ruflex.theme",value),theme);
    await page.goto("/");
    await page.setViewportSize({width:920,height:900});
    let session = "";
    async function open(readOnly: boolean, openEditor = true) {
      await page.getByLabel("Папка проекта").fill(path);
      await page.getByLabel("Только чтение",{exact:true}).setChecked(readOnly);
      const response = page.waitForResponse(r=>r.url()===base+"/open" && r.request().method()==="POST");
      await page.getByRole("button",{name:"Открыть проект",exact:true}).click();
      session = (await (await response).json()).session_id;
      await page.getByRole("navigation",{name:"Разделы Studio"}).getByRole("button",{name:"Обучение",exact:true}).click();
      const properties = page.getByRole("button",{name:"Скрыть свойства",exact:true});
      if (await properties.isVisible()) await properties.click();
      if (openEditor) await page.getByText("Начальные параметры Гаусса",{exact:true}).click();
    }
    const panel = page.getByTestId("native-initialization");
    const action = (name:string) => (["retry", "cancel"].includes(name) ? page : panel).locator(`[data-ruflex-action="init.${name}"]`);
    await open(false);
    await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme",theme);
    await action("catalog").focus();
    await page.keyboard.press("Enter");
    await expect(action("select")).toBeVisible();
    await expect(panel.getByText(/Исходная шкала/)).toBeVisible();
    await action("select").selectOption("3");  // first width
    await action("value").fill("0.125");
    await action("set").focus();
    await page.keyboard.press("Enter");
    await action("select").selectOption("0");  // first center
    await action("value").fill("0.1");
    await action("set").click();
    await action("preview").click();
    await expect(action("nearest")).toBeVisible();
    await action("nearest").focus();
    await page.keyboard.press("Enter");
    await expect(action("commit")).toHaveCount(0);
    await action("preview").click();
    await expect(panel.getByTestId("initialization-preview")).toContainText("0.100000001490116119384765625");
    const bounds = await panel.boundingBox();
    expect(bounds!.width).toBeLessThan(920);
    expect(await panel.evaluate(el=>el.scrollWidth)).toBeLessThanOrEqual(Math.ceil(bounds!.width)+1);
    await panel.screenshot({path:join(output,`preview-${theme}.png`)});
    const saved = page.waitForResponse(r=>r.url().endsWith("/initializations/commit"));
    await action("commit").click();
    const receipt = await (await saved).json();
    await expect(panel.getByTestId("initialization-saved")).toBeVisible();
    const runsUrl = () => base+`/${session}/training/runs`;
    expect(await (await page.request.get(runsUrl())).json()).toEqual([]);
    const fitRequests: unknown[] = [];
    let acceptedResponse = false;
    const ordinaryFits: string[] = [];
    page.on("request", r => { if (r.method()==="POST" && /\/training\/(run|study-jobs)$/.test(r.url())) ordinaryFits.push(r.url()); });
    // Drop the accepted response and status lookup; retry with the same immutable request.
    await page.route("**/initializations/fit",async route=>{
      fitRequests.push(route.request().postDataJSON());
      if(fitRequests.length===1) {
        const accepted = await route.fetch();
        expect(accepted.status()).toBe(202);
        acceptedResponse = true;
        await route.abort();
      } else await route.continue();
    });
    await page.route("**/initializations/jobs/*", route =>
      fitRequests.length < 2 ? route.abort() : route.continue());
    await action("fit").click();
    await expect(action("retry")).toBeEnabled();
    if (review) {
      await expect.poll(() => acceptedResponse).toBe(true);
      const settings = page.getByTestId("training-settings");
      const ordinary = page.locator('[data-ruflex-action="training.run"]');
      await settings.locator("summary").click();
      async function guard() {
        await expect(action("retry")).toBeEnabled();
        await expect(ordinary).toBeDisabled();
        await expect(page.locator('[data-ruflex-action="study.start"]')).toBeDisabled();
        await ordinary.evaluate(button => (button as HTMLButtonElement).click());
        expect(fitRequests).toHaveLength(1);
        expect(ordinaryFits).toEqual([]);
      }
      await settings.getByLabel("Случайное зерно обучения",{exact:true}).fill("19");
      await guard();
      await settings.getByLabel("Нормализация обучения",{exact:true}).selectOption("minmax");
      await guard();
      await settings.getByLabel("Правил на слой",{exact:true}).fill("6");
      await guard();
      await settings.getByLabel("Случайное зерно разбиения",{exact:true}).fill("33");
      await guard();
      await page.getByLabel("Модель для обучения",{exact:true}).selectOption("linear_regression");
      await guard();
      // Let the original job finish, while browser status remains unavailable.
      const request = fitRequests[0] as {request_id: string};
      await expect.poll(async () => (await (await page.request.get(base+`/${session}/training/initializations/jobs/${request.request_id}`)).json()).status).toBe("succeeded");
      // Replace the actual confirmed dataset, then hydrate a new read-only session.
      await post("/dataset/confirm",{session_id:session,csv_text:csv.replace("0,0,0","0,0,1"),target:"target",task:"regression"});
      await page.getByRole("button",{name:"Закрыть",exact:true}).click();
      await open(true,false);
      await expect(action("retry")).toBeVisible();
      await expect(action("retry")).toBeDisabled();
      await expect(action("cancel")).toBeDisabled();
      await expect(ordinary).toBeDisabled();
      await page.getByTestId("initialization-recovery").screenshot({path:join(output,`pending-readonly-${theme}.png`)});
      await page.getByRole("button",{name:"Закрыть",exact:true}).click();
      await open(false,false);
      await expect(action("retry")).toBeEnabled();
      await expect(ordinary).toBeDisabled();
    }
    await action("retry").click();
    await expect(page.getByTestId("initialization-job")).toContainText("Обучение завершено",{timeout:30_000});
    expect(fitRequests).toHaveLength(2);
    expect(fitRequests[1]).toEqual(fitRequests[0]);
    const [run] = await (await page.request.get(runsUrl())).json();
    expect(run).toMatchObject({initialization_artifact_sha256:receipt.sha256,initialization_state_sha256:receipt.state_sha256,
      split:{split_identity:split.split_identity,test_status:"LOCKED_NOT_EVALUATED"}});
    if (review) {
      expect(ordinaryFits).toEqual([]);
      await expect(action("retry")).toHaveCount(0);
      await expect(panel).toHaveCount(0);
      // Restore the original valid dataset to verify that the terminal job releases the guard.
      await post("/dataset/confirm",{session_id:session,csv_text:csv,target:"target",task:"regression"});
      await page.getByRole("button",{name:"Закрыть",exact:true}).click();
      await open(false);
      await expect(page.locator('[data-ruflex-action="training.run"]')).toBeEnabled();
      await expect(action("fit")).toBeEnabled();
      return;
    }
    const integrity = await (await page.request.get(base+`/${session}/integrity`)).json();
    expect(integrity.status,JSON.stringify(integrity.issues)).toBe("PASS");
    save("receipt.json",receipt); save("trained-run.json",run); save("integrity.json",integrity); save("fit-request.json",fitRequests[0]);
    await panel.screenshot({path:join(output,`trained-${theme}.png`)});
    if (theme === "dark") {
      await page.unroute("**/initializations/fit");
      const settings = page.getByTestId("training-settings");
      await settings.locator("summary").click();
      await settings.getByLabel("Эпохи",{exact:true}).fill("2000");
      await settings.getByLabel("Размер пакета",{exact:true}).fill("1");
      await settings.getByLabel("Ожидание улучшения",{exact:true}).fill("2000");
      await action("fit").click();
      await expect(action("cancel")).toBeEnabled();
      await action("cancel").click();
      await expect(page.getByTestId("initialization-job")).toContainText("Обучение отменено");
      expect(await (await page.request.get(runsUrl())).json()).toHaveLength(1);
      await settings.locator("summary").click();
    }
    await page.getByRole("button",{name:"Закрыть",exact:true}).click();
    await open(true);
    await expect(panel.getByTestId("initialization-saved")).toBeVisible();
    await action("saved").selectOption("");
    await action("saved").selectOption(receipt.sha256);
    await expect(action("fit")).toBeDisabled();
    await expect(page.getByTestId("initialization-job")).toContainText(theme === "dark" ? "Обучение отменено" : "Обучение завершено");
    await action("catalog").click();
    await expect(action("select")).toBeVisible();
  });
}
