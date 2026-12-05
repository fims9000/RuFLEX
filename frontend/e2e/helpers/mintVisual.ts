import { expect, type Page, type TestInfo } from "@playwright/test";

// The previous V1.3 image references are intentionally retained. In the
// explicitly selected owner-review run capture evidence, then continue the
// functional route. The default strict visual regression still compares.
export async function mintVisual(page: Page, info: TestInfo, name: string) {
  // CSS animation suppression does not stop animated image files.
  // Use the application's accessible static Ribbon mode before comparing.
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const ribbon of await page.locator(".ribbon-artwork img").all()) {
    await expect(ribbon).toHaveAttribute("src", "/ribbon.png");
    await ribbon.evaluate(async (element) => { await (element as HTMLImageElement).decode(); });
  }
  if (process.env.RUFLEX_MINT_OWNER_REVIEW === "1") {
    await page.screenshot({ path: info.outputPath(name), fullPage: true });
    await info.attach(name, { path: info.outputPath(name), contentType: "image/png" });
  } else {
    await expect(page).toHaveScreenshot(name, { fullPage: true, animations: "disabled" });
  }
}
