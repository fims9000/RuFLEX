import { defineConfig } from "@playwright/test";
import base from "./playwright.config";

if (process.env.VITE_RUFLEX_UI_LANG !== "ru" || !process.env.RUFLEX_MINT_SCREENSHOTS) {
  throw new Error("Mint capture requires Russian Studio and a separate receipt directory");
}
export default defineConfig({
  ...base, testIgnore: [], testMatch: ["**/mint-visual-capture.spec.ts"], retries: 0, workers: 1,
  use: { ...base.use, screenshot: "only-on-failure", trace: "retain-on-failure" },
});
