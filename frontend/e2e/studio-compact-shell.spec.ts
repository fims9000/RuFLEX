import { mintVisual } from "./helpers/mintVisual";
import { expect, test } from "@playwright/test";
import { tmpdir } from "node:os";
import { join } from "node:path";

for (const width of [720, 1100]) {
  test(`responsive project tools stay closed until requested at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 720 });
    await page.goto("/");
    await expect(page.locator(".inspector")).toBeHidden();
    await expect(page.locator(".explorer")).toBeHidden();
    await expect(page.getByRole("navigation", { name: "Workbench navigation" })).toHaveCount(0);
    await page.getByLabel("Project path").fill(join(tmpdir(), `ruflex-compact-default-${width}-${Date.now()}`));
    await page.getByLabel("Project name").fill(`Compact ${width}`);
    await page.getByRole("button", { name: "Create project", exact: true }).click();
    if (width === 720) await page.getByRole("button", { name: /^Sections ·/ }).click();
    await expect(page.getByRole("navigation", { name: "Workbench navigation" })).toBeVisible();
    if (width === 720) await page.getByRole("button", { name: /^Sections ·/ }).click();
    await expect(page.locator(".explorer")).toBeHidden();
    await expect(page.locator(".inspector")).toBeHidden();
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(1);
    await page.getByRole("button", { name: "Show properties", exact: true }).click();
    await expect(page.locator(".inspector")).toBeVisible();
    await page.getByRole("button", { name: "Hide properties", exact: true }).click();
    await expect(page.locator(".inspector")).toBeHidden();
  });
}

test("top navigation preserves the full desktop canvas with optional docks closed", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.getByLabel("Project path").fill(join(tmpdir(), `ruflex-top-nav-${Date.now()}`));
  await page.getByLabel("Project name").fill("Top navigation");
  await page.getByRole("button", { name: "Create project", exact: true }).click();
  const navigation = page.getByRole("navigation", { name: "Workbench navigation" });
  const workspace = page.locator(".workspace");
  for (const width of [1920, 1440, 1366, 1200, 1100, 920, 721]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(navigation).toBeVisible();
    const buttons = navigation.getByRole("button");
    await expect(buttons).toHaveCount(8);
    const canvas = await workspace.boundingBox();
    expect(canvas).not.toBeNull();
    expect(canvas!.x).toBeLessThanOrEqual(1);
    expect(canvas!.width).toBeGreaterThanOrEqual(width - 1);
    for (const button of await buttons.all()) {
      await expect(button).toBeInViewport({ ratio: 1 });
      const item = await button.boundingBox();
      expect(item!.y + item!.height).toBeLessThanOrEqual(canvas!.y + 1);
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(1);
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole("button", { name: "Show project explorer", exact: true }).click();
  await expect(page.locator(".explorer")).toBeVisible();
  // Mint moves the opt-in tree to the right. It must reduce the canvas, not shift its left edge.
  const dockedCanvas = (await workspace.boundingBox())!;
  const tree = (await page.locator(".explorer").boundingBox())!;
  expect(dockedCanvas.x).toBeLessThanOrEqual(1);
  expect(dockedCanvas.width).toBeLessThan(1440);
  expect(tree.x).toBeGreaterThanOrEqual(dockedCanvas.x + dockedCanvas.width - 1);
  await page.getByRole("button", { name: "Hide project explorer", exact: true }).click();
  await expect(page.locator(".explorer")).toBeHidden();
  expect((await workspace.boundingBox())!.x).toBeLessThanOrEqual(1);
});

test("compact Studio keeps every workbench and optional panel reachable", async ({ page }, testInfo) => {
  const path = join(tmpdir(), `ruflex-compact-studio-${Date.now()}`);
  await page.setViewportSize({ width: 920, height: 720 });
  await page.goto("/");
  await page.getByLabel("Project path").fill(path);
  await page.getByLabel("Project name").fill("Compact Studio route");
  await page.getByRole("button", { name: "Create project", exact: true }).click();

  await expect(page.locator(".bottom-panel")).toBeHidden();
  await expect(page.locator(".inspector")).toBeHidden();
  const navigation = page.getByRole("navigation", { name: "Workbench navigation" });
  for (const section of ["PROJECT", "DATA", "MODELS", "STUDIES", "ANALYSES", "EVIDENCE"]) {
    const item = navigation.getByTitle(section);
    await expect(item).toBeVisible();
    await item.click();
    await expect(item).toHaveAttribute("aria-current", "page");
  }
  await expect(page.locator(".workspace-header h1")).toHaveText("Evidence");
  await page.getByRole("button", { name: "Show properties" }).click();
  await expect(page.locator(".inspector")).toBeVisible();
  await page.getByRole("button", { name: "Hide properties" }).click();
  await page.getByRole("button", { name: "Show jobs panel" }).click();
  await expect(page.locator(".bottom-panel")).toBeVisible();
  await page.getByRole("button", { name: "Hide jobs panel" }).click();
  await navigation.getByTitle("PROJECT").click();
  await expect(page.getByRole("region", { name: "Optional quick start" })).toBeVisible();
  await page.getByRole("button", { name: "Show project explorer" }).click();
  await expect(page.locator(".project-object-tree")).toBeVisible();
  await expect(page.locator(".project-object-tree")).not.toContainText("Checking");
  await page.mouse.move(0, 0);
  await mintVisual(page, testInfo, "compact-studio-920.png");

  await page.setViewportSize({ width: 640, height: 720 });
  await page.getByRole("button", { name: /^Sections ·/ }).click();
  for (const section of ["PROJECT", "DATA", "MODELS", "STUDIES", "ANALYSES", "EVIDENCE"]) await expect(navigation.getByTitle(section)).toBeVisible();
  await page.getByRole("button", { name: /^Sections ·/ }).click();
  await page.getByRole("button", { name: "Hide project explorer" }).click();
  await expect(page.locator(".explorer")).toBeHidden();
  await page.getByRole("button", { name: "Show project explorer" }).click();
  await expect(page.locator(".explorer")).toBeVisible();
  await page.getByRole("button", { name: "Hide project explorer" }).click();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(1);
  const quickStart = page.getByRole("region", { name: "Optional quick start" });
  const importButton = quickStart.getByRole("button", { name: "Review or import data", exact: true });
  await expect(quickStart).toBeInViewport({ ratio: 1 });
  await expect(importButton).toBeInViewport({ ratio: 1 });
  await expect(importButton).toBeEnabled();
  await expect.poll(() => page.locator(".workspace").evaluate(workspace => workspace.clientHeight)).toBeGreaterThan(0);
  // Actionability (including hit testing) without changing the page before its snapshot.
  await importButton.click({ trial: true });
  await page.mouse.move(0, 0);
  await mintVisual(page, testInfo, "compact-studio-640.png");
});

test("compact Data continuation remains a short reachable footer", async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 640, height: 720 });
  await page.goto("/");
  await page.getByLabel("Project path").fill(join(tmpdir(), `ruflex-compact-data-${Date.now()}`));
  await page.getByLabel("Project name").fill("Compact Data footer");
  await page.getByRole("button", { name: "Create project", exact: true }).click();
  await page.getByRole("button", { name: /^Sections ·/ }).click();
  await page.getByRole("navigation", { name: "Workbench navigation" }).getByTitle("DATA").click();
  const footer = page.getByTestId("data-next-step");
  const next = footer.locator('[data-ruflex-action="dataset.continue"]');
  const scroll = page.locator(".workspace-scroll");
  for (const theme of ["light", "dark"]) {
    if (theme === "dark") await page.getByLabel("Toggle theme").click();
    await expect(page.locator("html")).toHaveAttribute("data-ruflex-theme", theme);
    await expect(footer).toBeInViewport({ ratio: 1 });
    await expect(next).toBeInViewport({ ratio: 1 });
    const before = (await footer.boundingBox())!;
    expect(before.height).toBeLessThanOrEqual(110);
    await scroll.evaluate((el) => { el.scrollTop = el.scrollHeight; });
    await expect(next).toBeInViewport({ ratio: 1 });
    expect(Math.abs((await footer.boundingBox())!.y - before.y)).toBeLessThanOrEqual(1);
    await scroll.evaluate((el) => { el.scrollTop = 0; });
    await page.getByLabel("CSV data").fill("x,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n7,0\n8,1\n");
    await page.getByLabel("Target", { exact: true }).fill("target");
    await page.getByRole("button", { name: "Inspect dataset", exact: true }).click();
    await expect(next).toBeEnabled();
    await next.click({ trial: true });
    expect((await footer.boundingBox())!.height).toBeLessThanOrEqual(110);
    await page.screenshot({ path: testInfo.outputPath(`compact-data-640-${theme}.png`) });
  }
  await next.click();
  // Continue is a real transition, not just an enabled button.
  await expect(page.getByRole("button", { name: /^Sections · Training/ })).toBeVisible();
});
