import { mintVisual } from "./helpers/mintVisual";
import { expect, test } from "@playwright/test";

test.describe("P0 visual foundation", () => {
  test("light shell, minimum viewport, collapsed panels and keyboard focus", async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await mintVisual(page, testInfo, "light-shell-1440x900.png");
    await expect(page.locator(".explorer")).toBeHidden();
    await expect(page.locator(".inspector")).toBeHidden();
    await expect(page.getByRole("navigation", { name: "Workbench navigation" })).toHaveCount(0);
    await expect(page.locator(".bottom-panel")).toBeHidden();
    await page.setViewportSize({ width: 1180, height: 720 });
    await page.keyboard.press("Tab");
    await expect(page.locator(":focus")).toBeVisible();
    await expect(page.getByRole("button", { name: "Create project", exact: true })).toBeInViewport();
    await expect(page.getByRole("button", { name: "Open project", exact: true })).toBeInViewport();
    await mintVisual(page, testInfo, "minimum-collapsed-focus.png");
  });

  test("dark shell and controlled offline error", async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto("/");
    await page.getByLabel("Toggle theme").click();
    await mintVisual(page, testInfo, "dark-shell-1440x900.png");
    await page.route("**/api/health", (route) => route.abort());
    await page.reload();
    await expect(page.locator(".error")).toBeVisible();
    await mintVisual(page, testInfo, "offline-error.png");
  });
});
