import { expect, type Page, type Locator } from "@playwright/test";

// These are the existing shell toggles, not alternative product routes.
export async function setPanel(page: Page, panel: "explorer" | "inspector", visible = true) {
  const names = panel === "explorer"
    ? /^(Show project explorer|Hide project explorer|Показать дерево проекта|Скрыть дерево проекта)$/
    : /^(Show properties|Hide properties|Показать свойства|Скрыть свойства)$/;
  const toggle = page.getByRole("button", { name: names });
  await expect(toggle).toBeVisible();
  if ((await toggle.getAttribute("aria-pressed")) !== String(visible)) await toggle.click();
  await expect(toggle).toHaveAttribute("aria-pressed", String(visible));
  const content = page.locator(`aside.tool-window.${panel}`);
  if (visible) await expect(content).toBeVisible();
  else await expect(content).toBeHidden();
}

export async function openDetails(details: Locator) {
  await expect(details).toBeVisible();
  if (await details.getAttribute("open") === null) await details.locator(":scope > summary").click();
  await expect(details).toHaveAttribute("open", "");
}
