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
      // The exact qualified Alpha screenshot exposed the legend sitting on
      // top of the x-axis tick labels. Check real SVG geometry in both themes.
      const membershipChart = page.getByLabel(label("Membership overview", "Функции принадлежности"), {exact:true});
      const svg = membershipChart.locator(".chart-canvas svg");
      await expect(svg).toBeVisible();
      await expect(svg.getByText("Low", {exact:true})).toBeVisible();
      const labels = await svg.evaluate(el => {
        const texts = Array.from(el.querySelectorAll("text"));
        const legends = texts.filter(t => ["Low", "Medium", "High"].includes(t.textContent?.trim() ?? ""));
        const ticks = texts.filter(t => /^-?\d+(?:[.,]\d+)?$/.test(t.textContent?.trim() ?? ""));
        return {legendCount:legends.length, tickCount:ticks.length,
          gap:Math.min(...ticks.map(t => t.getBoundingClientRect().top)) -
              Math.max(...legends.map(t => t.getBoundingClientRect().bottom))};
      });
      expect(labels.legendCount).toBe(3);
      expect(labels.tickCount).toBeGreaterThan(0);
      expect(labels.gap).toBeGreaterThanOrEqual(2);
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
        const overflowingControls = await grid.locator(column).evaluate(el => {
          const box = el.getBoundingClientRect();
          const parent = el.parentElement!.getBoundingClientRect();
          const failures = [...el.querySelectorAll("input, select, button, .mf-canvas, .chart-surface")].flatMap(child => {
            const r = child.getBoundingClientRect();
            if (r.left >= box.left - 1 && r.right <= box.right + 1) return [];
            const style = getComputedStyle(child);
            const ancestry = [];
            for (let ancestor = child.parentElement; ancestor && ancestor !== el; ancestor = ancestor.parentElement) {
              const ar = ancestor.getBoundingClientRect(), as = getComputedStyle(ancestor);
              ancestry.push({tag:ancestor.tagName, cls:ancestor.className, width:ar.width,
                scrollWidth:ancestor.scrollWidth, grid:as.gridTemplateColumns, display:as.display,
                minWidth:as.minWidth, maxWidth:as.maxWidth, overflow:as.overflowX});
            }
            return [{tag:child.tagName, cls:child.getAttribute("class"), label:child.getAttribute("aria-label") || child.textContent?.trim(), left:r.left-box.left, right:r.right-box.left, width:r.width, minWidth:style.minWidth, margin:style.margin, ancestry}];
          });
          return {columnWidth:box.width, gridWidth:parent.width, columnFits:box.left >= parent.left - 1 && box.right <= parent.right + 1, failures};
        });
        expect(overflowingControls, JSON.stringify(overflowingControls, null, 2)).toMatchObject({columnFits:true, failures:[]});
      }
      const old = await minimum.inputValue();
      await minimum.fill(String(Number(old) - 1));
      await expect(minimum).toHaveValue(String(Number(old) - 1));
      await minimum.fill(old);
      await expect(minimum).toHaveValue(old);
    });
  }
}
