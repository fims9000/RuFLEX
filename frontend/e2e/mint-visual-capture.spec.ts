import { expect, test, type Page, type Locator } from "@playwright/test";
import { join } from "node:path";
import { mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { randomUUID } from "node:crypto";

// Owner-review screenshots, not accepted visual baselines. Always use the
// real Studio and a new disposable practice project. No mocked data/results.
const output = process.env.RUFLEX_MINT_SCREENSHOTS;
if (!output) throw new Error("Use the Mint visual capture config and FULL_CHECK.cmd");
const nav = (page: Page) => page.getByRole("navigation", { name: "Разделы Studio" });
const action = (page: Page, id: string) => page.locator(`[data-ruflex-action="${id}"]`);
const select = async (page: Page, name: string) => {
  await nav(page).getByRole("button", { name, exact: true }).click();
  await expect(page.locator(".workspace")).toBeVisible();
};
async function snap(page: Page, name: string, anchor?: Locator) {
  await expect(page.locator(".app-shell")).toBeVisible();
  if (anchor) { await expect(anchor).toBeVisible(); await anchor.scrollIntoViewIfNeeded(); }
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(1);
  await page.evaluate(async () => { await document.fonts.ready; await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))); });
  await page.mouse.move(0, 0);
  await mkdir(output!, { recursive: true });
  await page.screenshot({ path: join(output!, name + ".png"), animations: "disabled", caret: "hide" });
}
async function start(page: Page) {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await expect(page.getByRole("button", {name:"Создать проект",exact:true})).toBeEnabled();
}
async function practice(page: Page) {
  await start(page);
  await page.getByLabel("Папка проекта").fill(join(tmpdir(), `rf-mint-${randomUUID()}`));
  await page.getByLabel("Название проекта").fill("Демонстрация — классификация");
  await page.getByLabel("Тип нового проекта").selectOption("practice");
  await page.getByRole("button", {name:"Создать проект",exact:true}).click();
  await expect(page.getByLabel("Модель для обучения")).toBeEnabled({timeout:30000});
  // The capture route never consumes the final test. Other pre-existing FULL
  // suites exercise the authorized synthetic TEST routes independently.
  await page.route(/\/api\/projects\/(?:research|analyses)\/final-test$/, async route => {
    if (route.request().method() === "POST") { await route.abort(); throw new Error("Unexpected final-test write in visual capture"); }
    await route.continue();
  });
}

test("Mint start, pause and dark shell", async ({page}) => {
  await start(page);
  await expect(page.locator(".brand-mark")).toHaveAttribute("src", "/ribbon.png");
  await expect(page.locator(".ribbon-artwork img")).toHaveAttribute("src", "/ribbon.png");
  await expect(page.locator(".ribbon-motion")).toBeDisabled();
  await page.emulateMedia({reducedMotion:"no-preference"});
  await expect(page.locator(".ribbon-artwork img")).toHaveAttribute("src", "/ribbon.gif");
  await page.getByRole("button",{name:"Пауза анимации",exact:true}).click();
  await expect(page.locator(".ribbon-artwork img")).toHaveAttribute("src", "/ribbon.png");
  await expect.poll(() => page.locator(".ribbon-artwork img").evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth > 0)).toBe(true);
  await snap(page,"01_start_light");
  await page.getByLabel("Сменить тему").click();
  await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme","dark");
  await snap(page,"02_start_dark");
});

test("Mint saved project, workbench navigation and compact layouts", async ({page}) => {
  test.setTimeout(120000);
  await practice(page);
  await select(page,"Проект");
  await expect(page.getByTestId("lineage-object-list")).toBeVisible();
  await expect(page.locator(".mint-project-hero")).toContainText("Демонстрация — классификация");
  await snap(page,"03_project");
  await select(page,"Данные");
  await expect(page.locator(".saved-dataset-preview")).toBeVisible();
  await expect(page.getByTestId("data-next-step")).toBeInViewport();
  await expect(page.getByTestId("mint-dataset-preview-plot")).toBeVisible();
  await snap(page,"04_data");
  await page.getByRole("link",{name:"Схема",exact:true}).click();
  await snap(page,"16_data_schema",page.locator("#mint-data-schema"));
  await select(page,"Модели");
  await expect(page.getByTestId("model-route-guide")).toBeVisible();
  await expect(page.locator(".mint-model-card").first()).toBeVisible();
  await snap(page,"05_models");
  await select(page,"Обучение");
  await expect(page.getByLabel("Модель для обучения")).toBeEnabled();
  await snap(page,"06_training_settings");
  await select(page,"Исследования");
  await expect(page.getByTestId("research-studio")).toBeVisible();
  await snap(page,"11_research");
  await select(page,"История");
  await expect(nav(page).getByRole("button",{name:"История",exact:true})).toHaveAttribute("aria-current","page");
  await expect(page.getByTestId("lineage-object-list")).toBeVisible();
  await page.getByRole("searchbox",{name:/Поиск сохранённых объектов/}).fill("__no_such_object__");
  await expect(page.getByText("Объекты не найдены",{exact:true})).toBeVisible();
  await page.getByRole("searchbox",{name:/Поиск сохранённых объектов/}).clear();
  await snap(page,"12_history");
  await select(page,"Данные");
  await page.getByLabel("Сменить тему").click();
  await page.setViewportSize({width:640,height:720});
  await expect(page.getByTestId("data-next-step")).toBeInViewport();
  await snap(page,"13_data_640_dark");
  await page.getByRole("button",{name:/^Разделы ·/}).click();
  await expect(nav(page).getByRole("button")).toHaveCount(8);
  for (const item of await nav(page).getByRole("button").all()) await expect(item).toBeInViewport();
  await snap(page,"14_menu_640_dark");
});

test("Mint real fit, validation and explanation", async ({page}) => {
  test.setTimeout(180000);
  await practice(page);
  await page.getByLabel("Модель для обучения").selectOption("decision_tree");
  const fit = page.waitForResponse(r => r.url().endsWith("/api/projects/training/run") && r.request().method() === "POST");
  await action(page,"training.run").click();
  expect((await fit).status()).toBe(201);
  await expect(page.getByTestId("training-status")).toHaveAttribute("data-state","completed");
  await snap(page,"07_training_result",page.getByTestId("trained-model-name"));
  await select(page,"Анализ");
  await action(page,"evaluation.save").click();
  const validation = page.getByRole("heading",{name:"Прогнозы на валидации",exact:true});
  await expect(validation).toBeVisible({timeout:30000});
  await snap(page,"08_validation",validation);
  const locked = page.getByRole("heading",{name:"Финальный тест закрыт",exact:true});
  await snap(page,"09_test_locked",locked);
  await page.getByRole("link",{name:"Внешний прогноз",exact:true}).click();
  await page.locator("#mint-external summary").click();
  await snap(page,"19_external_prediction",page.getByLabel("Модель для внешнего прогноза"));
  await select(page,"Доказательства");
  await page.getByLabel("Метод объяснения").selectOption("occlusion");
  await action(page,"explanation.generate").click();
  await expect(page.getByTestId("explanation-job")).toHaveAttribute("data-state","succeeded",{timeout:60000});
  await action(page,"explanation.check").click();
  await expect(page.getByTestId("explanation-check-status")).toHaveAttribute("data-status","PASSED_AVAILABLE_CHECKS",{timeout:60000});
  await snap(page,"10_evidence",page.getByTestId("explanation-attribution-chart"));
  await page.getByRole("link",{name:"Экспорт и сводка проверок",exact:true}).click();
  await page.locator("#mint-evidence-advanced > summary").click();
  await snap(page,"20_evidence_advanced",page.locator("#mint-evidence-advanced > summary"));
  await select(page,"Анализ");
  await page.getByLabel("Сменить тему").click();
  await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme","dark");
  await snap(page,"15_analysis_dark",validation);
});

// Use a separate disposable project: creating a FIS must not alter the
// decision-tree evidence capture or the user's own saved project.
test("Mint canonical FIS editor and rules", async ({page}) => {
  test.setTimeout(120000);
  await practice(page);
  await select(page,"Модели");
  await expect(action(page,"fis.create")).toBeEnabled();
  await action(page,"fis.create").click();
  await expect(page.locator(".fis-workspace")).toBeVisible({timeout:30000});
  await page.getByRole("link",{name:"Переменные и функции",exact:true}).click();
  await snap(page,"17_fis_editor",page.locator("#mint-fis-structure .variable-list"));
  await page.getByRole("link",{name:"Правила",exact:true}).click();
  await snap(page,"18_fis_rules",page.locator("#mint-fis-rules").getByRole("heading",{name:"Правила",exact:true}));
});
