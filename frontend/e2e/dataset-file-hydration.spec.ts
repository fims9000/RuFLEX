import { expect, test, type Page, type TestInfo } from "@playwright/test";
import { createHash, randomUUID } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

// Deterministic causal regression: delay only the dataset hydration GET via an
// explicit test barrier, never via a sleep. All inspection POSTs hit real API.
const csv = (tag: string) => Buffer.from(`sample_id,x,target\n${tag}-a,1,2\n${tag}-b,2,4\n${tag}-c,3,6\n`);
const digest = (data: Buffer) => createHash("sha256").update(data).digest("hex");
const preview = (page: Page) => page.getByLabel("Предпросмотр структуры файла", { exact: true });
const checking = (page: Page) => page.getByText("Проверка сохранённого набора данных…", { exact: true });
const input = (page: Page) => page.getByLabel("Файл CSV или XLSX");
const isDatasetGet = (response: { url(): string; request(): { method(): string } }) => /\/api\/projects\/[^/]+\/dataset$/.test(response.url()) && response.request().method() === "GET";

function capture(page: Page, info: TestInfo) {
  const trace = { hydrationHeld: false, selected: false, hydrationStatus: null as number | null, hydrationResolvedInUi: false, inspect: [] as Array<{ sessionId: string; filename: string; digest: string }>, mutationPosts: 0, stage: "start" };
  page.on("request", (request) => {
    if (request.method() !== "POST") return;
    const path = new URL(request.url()).pathname;
    if (path === "/api/projects/dataset/import/inspect") {
      const body = request.postDataJSON();
      trace.inspect.push({ sessionId: body.session_id, filename: body.filename, digest: digest(Buffer.from(body.content_base64, "base64")) });
    }
    if (["/api/projects/dataset/import", "/api/projects/dataset/confirm"].includes(path)) trace.mutationPosts += 1;
  });
  return { trace, save: () => { const file = info.outputPath("timeline.json"); mkdirSync(dirname(file), { recursive: true }); writeFileSync(file, JSON.stringify(trace, null, 2)); } };
}

async function holdFirstHydration(page: Page, fail = false) {
  let release!: () => void;
  let started!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const entered = new Promise<void>((resolve) => { started = resolve; });
  let first = true;
  await page.route("**/api/projects/*/dataset", async (route) => {
    if (!first || route.request().method() !== "GET") { await route.continue(); return; }
    first = false;
    started();
    await gate;
    if (fail) await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ detail: "PR1 test: dataset state unavailable" }) });
    else await route.continue();
  });
  return { entered, release };
}

async function createEmpty(page: Page) {
  await page.getByLabel("Папка проекта").fill(join(tmpdir(), `ruflex-pilot-hydration-${randomUUID()}`));
  await page.getByLabel("Название проекта").fill("PR1 synthetic hydration regression");
  await page.getByLabel("Тип нового проекта").selectOption("empty");
  const created = page.waitForResponse((r) => r.url().endsWith("/api/projects") && r.request().method() === "POST");
  await page.getByRole("button", { name: "Создать проект", exact: true }).click();
  const response = await created;
  expect(response.status()).toBe(201);
  const sessionId = (await response.json()).session_id as string;
  await page.getByRole("navigation", { name: "Разделы Studio" }).getByRole("button", { name: "Данные" }).click();
  return sessionId;
}
async function choose(page: Page, name: string, bytes: Buffer) {
  await input(page).setInputFiles({ name, mimeType: "text/csv", buffer: bytes });
  await expect(page.getByText(`Выбран ${name}`, { exact: false })).toBeVisible();
}

test.describe("PILOT-READINESS-01 import hydration", () => {
  test.skip(process.env.VITE_RUFLEX_UI_LANG !== "ru", "Run with VITE_RUFLEX_UI_LANG=ru");
  test.beforeEach(async ({ page }) => { await page.setViewportSize({ width: 1280, height: 850 }); });
  test("causal: selection during hydration is inspected after verified empty state", async ({ page }, info) => {
    test.setTimeout(60_000);
    const { trace, save } = capture(page, info);
    const barrier = await holdFirstHydration(page);
    try {
      await page.goto("/");
      const sessionId = await createEmpty(page);
      await barrier.entered;
      await expect(checking(page)).toBeVisible();
      trace.hydrationHeld = true;
      const bytes = csv("causal");
      await choose(page, "causal.csv", bytes);
      trace.selected = true;
      expect(trace.inspect).toEqual([]);
      const hydrated = page.waitForResponse(isDatasetGet);
      barrier.release();
      trace.hydrationStatus = (await hydrated).status();
      expect(trace.hydrationStatus).toBe(404);
      await expect(checking(page)).toHaveCount(0);
      trace.hydrationResolvedInUi = true;
      trace.stage = "await_preview_after_verified_empty";
      await expect(preview(page), "PR1_CAUSAL_RED: selected CSV must be inspected after verified empty state").toBeVisible();
      expect(trace.inspect).toEqual([{ sessionId, filename: "causal.csv", digest: digest(bytes) }]);
      expect(trace.mutationPosts).toBe(0);
      await expect(preview(page)).toContainText("causal.csv");
      await expect(page.getByLabel("Роль столбца sample_id")).toBeVisible();
      trace.stage = "passed";
    } finally { barrier.release(); save(); }
  });

  test("negative: hydration error blocks inspection; explicit retry inspects only latest selection", async ({ page }, info) => {
    test.setTimeout(60_000);
    const { trace, save } = capture(page, info);
    const barrier = await holdFirstHydration(page, true);
    try {
      await page.goto("/");
      const sessionId = await createEmpty(page);
      await barrier.entered;
      await expect(checking(page)).toBeVisible();
      trace.hydrationHeld = true;
      await choose(page, "old.csv", csv("old"));
      const bytes = csv("latest");
      await choose(page, "latest.csv", bytes);
      trace.selected = true;
      const failed = page.waitForResponse(isDatasetGet);
      barrier.release();
      trace.hydrationStatus = (await failed).status();
      expect(trace.hydrationStatus).toBe(503);
      await expect(page.getByText("Не удалось проверить сохранённые данные.", { exact: true })).toBeVisible();
      await expect(preview(page)).toHaveCount(0);
      expect(trace.inspect).toEqual([]);
      expect(trace.mutationPosts).toBe(0);
      await expect(page.locator('[data-ruflex-action="dataset.continue"]')).toBeDisabled();
      const retry = page.waitForResponse(isDatasetGet);
      await page.getByRole("button", { name: "Повторить проверку данных", exact: true }).click();
      expect((await retry).status()).toBe(404);
      await expect(checking(page)).toHaveCount(0);
      trace.hydrationResolvedInUi = true;
      await expect(preview(page)).toBeVisible();
      await expect(preview(page)).toContainText("latest.csv");
      expect(trace.inspect).toEqual([{ sessionId, filename: "latest.csv", digest: digest(bytes) }]);
      expect(trace.mutationPosts).toBe(0);
      trace.stage = "passed";
    } finally { barrier.release(); save(); }
  });

  test("negative: closing during hydration cancels queued file; new session inspects its own file", async ({ page }, info) => {
    test.setTimeout(60_000);
    const { trace, save } = capture(page, info);
    const barrier = await holdFirstHydration(page);
    try {
      await page.goto("/");
      const first = await createEmpty(page);
      await barrier.entered;
      await expect(checking(page)).toBeVisible();
      trace.hydrationHeld = true;
      await choose(page, "abandoned.csv", csv("abandoned"));
      trace.selected = true;
      expect(trace.inspect).toEqual([]);
      await page.getByRole("button", { name: "Закрыть", exact: true }).click();
      await expect(page.getByLabel("Папка проекта")).toBeVisible();
      barrier.release();
      const second = await createEmpty(page);
      expect(second).not.toBe(first);
      await expect(page.locator('[data-ruflex-action="dataset.import"]')).toBeEnabled();
      trace.hydrationResolvedInUi = true;
      await expect(page.getByText("Выбран abandoned.csv", { exact: false })).toHaveCount(0);
      expect(trace.inspect).toEqual([]);
      const bytes = csv("new-session");
      await choose(page, "new-session.csv", bytes);
      await expect(preview(page)).toBeVisible();
      await expect(preview(page)).toContainText("new-session.csv");
      expect(trace.inspect).toEqual([{ sessionId: second, filename: "new-session.csv", digest: digest(bytes) }]);
      expect(trace.mutationPosts).toBe(0);
      trace.stage = "passed";
    } finally { barrier.release(); save(); }
  });
});
