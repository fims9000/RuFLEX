// Use the existing Playwright setup, with services started by the real START.cmd.
import { defineConfig } from "@playwright/test";
import base from "./playwright.config";
import { resolve } from "node:path";
const output = process.env.RUFLEX_PR01_AUTO_DIR;
if (!output) throw new Error("Use START_PARITY_CHECK.cmd");
const phase = process.env.RUFLEX_PR01_AUTO_PHASE ?? "main";
export default defineConfig({
  ...base, webServer: undefined, testIgnore: [], testMatch: ["**/product-parity.spec.ts"], workers: 1, retries: 0,
  outputDir: resolve(output,"playwright-"+phase),
  reporter: [["list"],["json",{outputFile:resolve(output,"playwright-"+phase+".json")}],["junit",{outputFile:resolve(output,"playwright-"+phase+".xml")}]],
  use: {...base.use,baseURL:"http://127.0.0.1:15174",screenshot:"only-on-failure",trace:"retain-on-failure"},
});
