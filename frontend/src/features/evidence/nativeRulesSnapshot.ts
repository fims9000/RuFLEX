import type { NativeRules } from "../../api";

const sha256 = (value: unknown): value is string => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);

type Binding = {
  runId: string; revision: string | null; modelSha: string | undefined;
  preprocessingSha: string | null | undefined;
};

/** Bind the trusted inspector response to the current UI selection and history. */
export function nativeRulesMatch(rules: NativeRules, selection: Binding): boolean {
  return !!rules && rules.schema_version === 1 && rules.editable === false
    && rules.source_run_id === selection.runId && rules.revision_id === selection.revision
    && sha256(rules.model_sha256) && rules.model_sha256 === selection.modelSha
    && sha256(rules.preprocessing_sha256) && rules.preprocessing_sha256 === selection.preprocessingSha
    && sha256(rules.rules_sha256) && Array.isArray(rules.layers)
    && Array.isArray(rules.feature_columns) && typeof rules.scope === "string";
}

/** IDs are UUIDs in production; never allow filename path components. */
export function nativeRulesFilename(runId: string, revision: string | null): string {
  const safe = (value: string) => value.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64) || "unknown";
  return `native-rules-${safe(runId)}-${revision === null ? "original" : safe(revision)}.json`;
}

/** Download the exact UTF-8 inspector JSON. Never reconstruct it from JS numbers. */
export function nativeRulesDownload(json: string, selection: Binding): {blob: Blob; filename: string} {
  if (!nativeRulesMatch(JSON.parse(json) as NativeRules, selection)) {
    throw new Error("Native rule snapshot binding mismatch.");
  }
  return {blob: new Blob([json], {type: "application/json"}),
    filename: nativeRulesFilename(selection.runId, selection.revision)};
}

/** JSON-style display with the sign of binary64 zero retained. */
export function formatNativeParameter(value: unknown): string {
  if (Object.is(value, -0)) return "-0.0";
  if (Array.isArray(value)) return `[${value.map(formatNativeParameter).join(",")}]`;
  if (value !== null && typeof value === "object") {
    return `{${Object.entries(value).map(([key, item]) => `${JSON.stringify(key)}:${formatNativeParameter(item)}`).join(",")}}`;
  }
  return JSON.stringify(value) ?? "—";
}
