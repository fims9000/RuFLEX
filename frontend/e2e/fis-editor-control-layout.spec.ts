import {expect, test} from "@playwright/test";

const ru = process.env.VITE_RUFLEX_UI_LANG === "ru";
const label = (en: string, russian: string) => ru ? russian : en;

for (const theme of ["dark", "light"] as const) {
  for (const width of [1440, 1920]) {
    test(`FIS controls fit their columns at ${width} in ${theme}`, async ({page}, info) => {
      const height = width === 1440 ? 960 : 1080;
      await page.setViewportSize({width, height});
      const api = "http://127.0.0.1:8010/api/projects";
      const path = info.outputPath("fis");
      async function post(route: string, data: object) {
        const r = await page.request.post(api + route, {data});
        expect(r.ok(), await r.text()).toBeTruthy();
        return r.status() === 204 ? undefined : r.json();
      }
      const {session_id} = await post("", {name: "FIS layout", path});
      await post("/dataset/confirm", {session_id, csv_text: "x,y,target\n1,2,0\n2,3,1\n3,4,0\n4,5,1\n", target: "target", task: "binary_classification"});
      const spec = await post("/fis/default", {session_id, name: "FIS layout"});
      await post("/fis/save", {session_id, spec});
      await post("/close", {session_id});
      await page.addInitScript(value => localStorage.setItem("ruflex.theme", value), theme);
      await page.goto("/");
      await page.getByLabel(label("Project path", "Папка проекта")).fill(path);
      await page.getByRole("button", {name: label("Open project", "Открыть проект"), exact: true}).click();
      const nav = page.getByRole("navigation", {name: label("Workbench navigation", "Разделы Studio")});
      await (ru ? nav.getByRole("button", {name: "Модели", exact: true}) : nav.getByTitle("MODELS")).click();
      if (width === 1920) {
        if (await page.getByRole("button", {name: label("Hide project explorer", "Скрыть дерево проекта"), exact: true}).isVisible()) await page.getByRole("button", {name: label("Hide project explorer", "Скрыть дерево проекта"), exact: true}).click();
        if (await page.getByRole("button", {name: label("Hide properties", "Скрыть свойства"), exact: true}).isVisible()) await page.getByRole("button", {name: label("Hide properties", "Скрыть свойства"), exact: true}).click();
      }
      await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme", theme);
      const left = page.locator(".fis-workspace .variable-list");
      const minimum = left.getByLabel("Output minimum");
      await expect(minimum).toBeVisible();
      await left.evaluate(el => el.scrollIntoView({block: "start"}));
      await page.screenshot({path: info.outputPath(`fis-${width}-${theme}.png`)});
      const overflowing = await left.evaluate(el => {
        const box = el.getBoundingClientRect();
        return Array.from(el.querySelectorAll("input,select,button")).flatMap(control => {
          const rect = control.getBoundingClientRect();
          return rect.left < box.left - 1 || rect.right > box.right + 1
            ? [{control: control.getAttribute("aria-label") || control.textContent?.trim() || control.tagName,
              width: Math.round(rect.width), right: Math.round(rect.right - box.left), column: Math.round(box.width)}] : [];
        });
      });
      expect(overflowing).toEqual([]);
      const grid = page.locator(".fis-workspace .designer-grid");
      for (const column of [".variable-list", ".fis-main", ".fis-run-panel"]) {
        const bounds = await grid.locator(column).evaluate(el => {
          const box = el.getBoundingClientRect();
          const parent = el.parentElement!.getBoundingClientRect();
          const fits = [...el.querySelectorAll("input, select, button, .mf-canvas, .chart-surface")].every(child => {
            const r = child.getBoundingClientRect();
            return r.left >= box.left - 1 && r.right <= box.right + 1;
          });
          return fits && box.left >= parent.left - 1 && box.right <= parent.right + 1;
        });
        expect(bounds, column).toBe(true);
      }
      const old = await minimum.inputValue();
      await minimum.fill(String(Number(old) - 1));
      await expect(minimum).toHaveValue(String(Number(old) - 1));
      await minimum.fill(old);
      await expect(minimum).toHaveValue(old);
    });
  }
}
