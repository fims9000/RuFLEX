import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => { vi.unstubAllEnvs(); vi.resetModules(); });

describe("release presentation language", () => {
  it("localizes restored operation states and metrics without altering unknown diagnostics", async () => {
    vi.stubEnv("VITE_RUFLEX_UI_LANG", "ru");
    vi.resetModules();
    const { uiMetric, uiStatus, uiEvidenceMessage } = await import("./language");
    expect(uiMetric("r2", "R2")).toBe("R²");
    expect(uiMetric("accuracy")).toBe("Доля верных ответов");
    expect(uiStatus("USED_PARTIAL")).toBe("Тест прерван · частичный результат");
    expect(uiEvidenceMessage("Requested evidence operation persisted its canonical output.")).toBe("Результат сохранён.");
    expect(uiEvidenceMessage("probability")).toBe("Вероятность");
    expect(uiEvidenceMessage("WinError 5: unknown path")).toBe("WinError 5: unknown path");
  });
  it("preserves English presentation and canonical fallback values", async () => {
    vi.stubEnv("VITE_RUFLEX_UI_LANG", "en");
    vi.resetModules();
    const { uiMetric, uiStatus, uiEvidenceMessage } = await import("./language");
    expect(uiMetric("r2", "R2")).toBe("R2");
    expect(uiMetric("future_metric")).toBe("future_metric");
    expect(uiStatus("USED_PARTIAL")).toBe("USED_PARTIAL");
    expect(uiEvidenceMessage("probability")).toBe("probability");
  });
});
