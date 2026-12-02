import type { DatasetState } from "../../api";

// Display-only view of exactly the rows already visible in the saved preview.
// Never reads a split, fits a transform, or estimates the full distribution.
export function previewScatter(dataset: DatasetState) {
  const rows = dataset.preview.slice(0, 12);
  const columns = new Set(dataset.profile.columns.filter(c => c.semantic_type === "numeric").map(c => c.name));
  const numeric = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
  const axes = dataset.contract.feature_columns.filter(name => columns.has(name) && rows.some(row => numeric(row[name]))).slice(0, 2);
  if (axes.length < 2) return null;
  const [x, y] = axes;
  const groups = new Map<string | null, [number, number][]>();
  let count = 0;
  for (const row of rows) {
    const a = row[x], b = row[y];
    if (!numeric(a) || !numeric(b)) continue;
    const target = row[dataset.contract.target];
    const key = dataset.contract.task === "binary_classification" && (typeof target === "string" && target.trim() !== "" || numeric(target)) ? String(target) : null;
    const values = groups.get(key) ?? [];
    values.push([a, b]); groups.set(key, values); count++;
  }
  if (!count) return null;
  return { x, y, rows: rows.length, count, groups: Array.from(groups, ([label, data]) => ({ label, data })) };
}
