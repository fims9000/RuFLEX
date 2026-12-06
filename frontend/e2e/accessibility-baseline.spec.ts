import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";

function projectPath(): string {
  return join(tmpdir(), `ruflex-a11y-${Date.now()}-${Math.random().toString(16).slice(2)}`);
}

async function assertBaseline(page: Page, workspace: string): Promise<void> {
  const results = await new AxeBuilder({ page }).analyze();
  const blocking = results.violations.filter((violation) => ["critical", "serious"].includes(violation.impact ?? ""));
  expect(blocking, `${workspace}: ${blocking.map((item) => item.id).join(", ")}`).toEqual([]);
  const horizontalOverflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(horizontalOverflow, `${workspace}: page-level horizontal overflow`).toBeLessThanOrEqual(1);
}

test("accessibility baseline covers the primary Studio workspaces", async ({ page }, testInfo) => {
  const path = projectPath();
  await page.setViewportSize({ width: 1180, height: 720 });
  await page.goto("/");
  await assertBaseline(page, "Project");

  await page.getByLabel("Project path").fill(path);
  await page.getByLabel("Project name").fill("Accessibility baseline");
  await page.getByRole("button", { name: "Create project", exact: true }).click();
  const navigation = page.getByRole("navigation", { name: "Workbench navigation" });
  await expect(navigation.getByRole("button", { name: "P", exact: true })).toHaveAttribute("aria-description", "Open project workspace");
  await expect(navigation.getByRole("button", { name: "P", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(navigation.getByRole("button", { name: "P", exact: true }).locator(".rail-label")).toHaveText("Project");
  await expect(navigation.getByRole("button", { name: "A", exact: true })).not.toHaveAttribute("aria-current");
  for (const [section, label] of [["PROJECT", "Project"], ["MODELS", "Models"], ["STUDIES", "Training"], ["ANALYSES", "Analysis"], ["EVIDENCE", "Evidence"]]) {
    await expect(navigation.getByTitle(section).locator(".rail-label")).toHaveText(label);
    await expect(navigation.getByTitle(section).locator(".rail-label")).toBeVisible();
  }
  await page.screenshot({ path: testInfo.outputPath("visible-workbench-navigation.png") });
  await page.getByRole("navigation", { name: "Workbench navigation" }).getByTitle("DATA").click();
  await page.getByLabel("CSV data").fill("x,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n7,0\n8,1\n");
  await page.getByRole("button", { name: "Inspect dataset", exact: true }).click();
  await assertBaseline(page, "Data");
  await page.getByRole("button", { name: "Confirm dataset contract", exact: true }).click();

  await page.getByTitle("STUDIES").click();
  await expect(page.getByRole("heading", { name: "Train a model revision", exact: true })).toBeVisible();
  await expect(page.getByText("Canonical train-only preprocessing · held-out test remains locked.", { exact: true })).toBeVisible();
  await page.getByTestId("model-capability-details").locator("summary").click();
  await expect(page.getByRole("region", { name: "Model adapter capabilities table" })).toHaveAttribute("tabindex", "0");
  await assertBaseline(page, "Training and Stability Lab");

  await page.getByTitle("ANALYSES").click();
  await expect(navigation.getByRole("button", { name: "A", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(navigation.getByRole("button", { name: "A", exact: true }).locator(".rail-label")).toBeVisible();
  await assertBaseline(page, "Evaluation");
  await page.getByTitle("EVIDENCE").click();
  await assertBaseline(page, "Evidence Assurance and Bundle");
});

test("dark Studio keeps the project entry readable", async ({ page }) => {
  await page.setViewportSize({ width: 920, height: 720 });
  await page.goto("/");
  await page.getByLabel("Toggle theme").click();
  await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme", "dark");
  await expect(page.locator(".g-root_theme_dark")).toBeVisible();
  await assertBaseline(page, "Dark project entry");
  await expect(page.getByLabel("Project path")).toBeVisible();
});

test("project action palette changes atomically in both theme directions", async ({ page }) => {
  await page.setViewportSize({ width: 920, height: 720 });
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme", "light");
  await expect(page.getByRole("button", { name: "Create project", exact: true })).toBeVisible();
  for (const [theme, foreground, background] of [
    ["dark", "rgb(233, 243, 237)", "rgb(55, 88, 73)"],
    ["light", "rgb(33, 73, 60)", "rgb(191, 232, 213)"],
  ] as const) {
    const actual = await page.getByLabel("Toggle theme").evaluate((toggle, nextTheme) => {
      const primary = document.querySelector<HTMLElement>(".project-action.primary");
      if (!primary || !(toggle instanceof HTMLButtonElement)) {
        throw new Error("Missing project entry or theme toggle");
      }
      const root = document.documentElement;
      const read = () => {
        const style = getComputedStyle(primary);
        return { foreground: style.color, background: style.backgroundColor };
      };
      // Force the previous palette to be computed before switching.
      // Observe the very first theme mutation, not a delayed settled frame.
      read();
      return new Promise<ReturnType<typeof read>>((resolve) => {
        const observer = new MutationObserver(() => {
          if (root.dataset.ruflexTheme !== nextTheme) return;
          observer.disconnect();
          resolve(read());
        });
        observer.observe(root, { attributes: true, attributeFilter: ["data-ruflex-theme"] });
        toggle.click();
      });
    }, theme);
    expect(actual, `Atomic palette: ${theme}`).toEqual({ foreground, background });
    await expect(page.locator(`.g-root_theme_${theme}`)).toBeVisible();
  }
});
