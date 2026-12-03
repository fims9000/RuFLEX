import { existsSync, readdirSync } from "node:fs";
import { delimiter, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "@playwright/test";

const frontendRoot = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(frontendRoot, "..");
const pythonCandidates = [
  resolve(repoRoot, ".venv/Scripts/python.exe"),
  resolve(repoRoot, ".venv/bin/python"),
  resolve(repoRoot, "../venv/Scripts/python.exe"),
  resolve(repoRoot, "../venv/bin/python"),
].filter((candidate): candidate is string => Boolean(candidate));
const defaultPython = process.platform === "win32" ? "python" : "python3";
const python = process.env.RUFLEX_PYTHON || pythonCandidates.find((candidate) => existsSync(candidate)) || defaultPython;
// Workbook fixtures must use the same interpreter as the API on every platform.
process.env.RUFLEX_PYTHON = python;
const testUiLanguage = process.env.VITE_RUFLEX_UI_LANG ?? "en";

// Keep the Playwright-managed browser revision next to the worktree unless the
// caller deliberately supplies another cache. This avoids stale global browser
// caches without hard-coding one developer's absolute repository path.
process.env.PLAYWRIGHT_BROWSERS_PATH ??= resolve(repoRoot, ".playwright-browsers");

function localChromiumExecutable(): string | undefined {
  const browserRoot = process.env.PLAYWRIGHT_BROWSERS_PATH!;
  if (!existsSync(browserRoot)) return undefined;
  const chromiumDirectory = readdirSync(browserRoot)
    .filter((entry) => entry.startsWith("chromium-"))
    .sort()
    .at(-1);
  if (!chromiumDirectory) return undefined;
  const executable = process.platform === "win32"
    ? join(browserRoot, chromiumDirectory, "chrome-win64", "chrome.exe")
    : join(browserRoot, chromiumDirectory, "chrome-linux64", "chrome");
  return existsSync(executable) ? executable : undefined;
}

// A partially completed `playwright install chromium` can contain Chrome for
// Testing but not the optional headless-shell archive. Use that installed
// Chromium explicitly, while preserving a caller-provided executable override.
const chromiumExecutable = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE ?? localChromiumExecutable();

export default defineConfig({
  testDir: "./e2e",
  // These existing native START suites need prepared isolated fixtures and ports.
  // They run via their own configs; collecting them in the default suite fails
  // before the first test because the fixture directory does not exist.
  testIgnore: ["**/pr01-close.spec.ts", "**/product-parity.spec.ts", "**/final-restore.spec.ts", "**/mint-visual-capture.spec.ts"],
  timeout: 30_000,
  // The Studio acceptance suite shares one FastAPI/Vite development-server pair.
  // Serial execution keeps the browser checks deterministic: concurrent workers
  // can otherwise starve stateful UI requests and turn an enabled control into a
  // timeout without representing a product defect.
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:5174",
    headless: true,
    launchOptions: {
      executablePath: chromiumExecutable,
      args: ["--disable-gpu"],
    },
  },
  webServer: [
    {
      command: `"${python}" -m uvicorn ruflex.api.main:app --host 127.0.0.1 --port 8010`,
      cwd: repoRoot,
      ...(process.env.RUFLEX_QA_SERVER_LOGS === "1" ? { stdout: "pipe" as const, stderr: "pipe" as const } : {}),
      env: {
        PYTHONPATH: [resolve(repoRoot, "src"), process.env.PYTHONPATH].filter(Boolean).join(delimiter),
      },
      url: "http://127.0.0.1:8010/api/health",
      reuseExistingServer: false,
    },
    {
      command: `"${process.execPath}" "${resolve(frontendRoot, "node_modules/vite/bin/vite.js")}" --host 127.0.0.1 --port 5174 --strictPort`,
      cwd: frontendRoot,
      env: { VITE_RUFLEX_UI_LANG: testUiLanguage, VITE_RUFLEX_API_URL: "http://127.0.0.1:8010" },
      url: "http://127.0.0.1:5174",
      reuseExistingServer: false,
    },
  ],
});
