import { useEffect, useState } from "react";
import type { DatasetConfirmation, SplitContract, TrainingRun, TrainDatasetStatistics as Statistics } from "../../api";
import { studioApi } from "../../api";
import { Button } from "../../components/StudioPrimitives";
import { ui } from "../../design/language";
import { formatEvidenceNumber } from "../training/formatEvidenceNumber";

type Props = {sessionId: string; contract: DatasetConfirmation["contract"]; runs: TrainingRun[]; runListStatus: string; runListError: string | null; onRetryRuns: () => void};

export function TrainDatasetStatistics({sessionId, contract, runs, runListStatus, runListError, onRetryRuns}: Props) {
  const [open, setOpen] = useState(false);
  const [splits, setSplits] = useState<SplitContract[]>([]);
  const [status, setStatus] = useState<"idle"|"loading"|"loaded"|"error">("idle");
  const [error, setError] = useState("");
  const [selected, setSelected] = useState("");
  const [result, setResult] = useState<Statistics | null>(null);
  const [statsError, setStatsError] = useState("");
  const [busy, setBusy] = useState(false);
  const [reload, setReload] = useState(0);
  const [request, setRequest] = useState(0);
  const matchingRuns = runs.filter((r) => r.dataset_fingerprint === contract.dataset_fingerprint && r.dataset_artifact_sha256 === contract.source_artifact_sha256 && r.preprocessing_artifact_sha256 && r.transform_pipeline_id && r.split.split_identity);
  useEffect(() => {
    if (!open) return;
    let current = true;
    setStatus("loading"); setError("");
    studioApi.listSplitContracts(sessionId).then((items) => {
      if (current) {setSplits(items.filter(s => s.dataset_fingerprint === contract.dataset_fingerprint)); setStatus("loaded");}
    }).catch((e: unknown) => {if (current) {setError(e instanceof Error ? e.message : String(e)); setStatus("error");}});
    return () => { current = false; };
  }, [open, sessionId, contract.dataset_fingerprint, reload]);
  // A change of project/dataset remounts the component. A change of source
  // cancels display of any in-flight response, not just its loading indicator.
  useEffect(() => {
    if (!open || !selected || request === 0) return;
    let current = true;
    const [kind, id] = selected.split(":");
    if (kind !== "run_id" && kind !== "split_id") return;
    setBusy(true); setStatsError(""); setResult(null);
    studioApi.getTrainDatasetStatistics(sessionId, kind, id).then((data) => {
      if (!current) return;
      if (data.scope !== "TRAIN" || data.dataset_fingerprint !== contract.dataset_fingerprint || data.dataset_artifact_sha256 !== contract.source_artifact_sha256 || data[kind] !== id) throw new Error(ui("Statistics identity mismatch", "Несовпадение источника статистики"));
      setResult(data);
    }).catch((e: unknown) => {if (current) setStatsError(e instanceof Error ? e.message : String(e));}).finally(() => {if (current) setBusy(false);});
    return () => {current = false;};
  }, [open, selected, sessionId, contract.dataset_fingerprint, contract.source_artifact_sha256, request]);
  const format = (v: number | null) => v === null ? "—" : formatEvidenceNumber(v, 4);
  return <details className="comparison-card" id="mint-data-statistics" tabIndex={-1} data-testid="train-dataset-statistics" open={open} onToggle={event => {setOpen(event.currentTarget.open); if (!event.currentTarget.open) {setResult(null); setRequest(0); setBusy(false);}}}>
    <summary><strong>{ui("Feature statistics and correlation · TRAIN", "Статистика признаков и корреляция · TRAIN")}</strong></summary>
    <p>{ui("Raw model features from a saved TRAIN partition only; target, IDs, excluded columns, VALIDATION and TEST are not included. No fit or new split.", "Только исходные признаки модели из сохранённой выборки TRAIN. Цель, ID, исключённые столбцы, VALIDATION и TEST не входят в расчёт. Без обучения и нового разбиения.")}</p>
    {status === "loading" && <p role="status">{ui("Loading saved splits…", "Загрузка сохранённых разбиений…")}</p>}
    {status === "error" && <div role="alert" className="error">{error}<Button view="outlined" onClick={() => setReload(n=>n+1)}>{ui("Retry splits", "Повторить загрузку разбиений")}</Button></div>}
    {runListStatus === "error" && <div role="alert" className="error">{runListError}<Button view="outlined" onClick={onRetryRuns}>{ui("Retry runs", "Повторить загрузку запусков")}</Button></div>}
    <label className="field-label">{ui("Saved TRAIN source", "Сохранённый источник TRAIN")}<select aria-label={ui("Saved TRAIN source", "Сохранённый источник TRAIN")} value={selected} onChange={event => {setSelected(event.target.value); setResult(null); setStatsError(""); setBusy(false); setRequest(0);}}>
      <option value="">{ui("Select a split or trained model", "Выберите разбиение или обученную модель")}</option>
      {status === "loaded" && splits.map(s => <option key={s.split_id} value={`split_id:${s.split_id}`}>{s.family} · {s.split_id.slice(0,12)} {ui("· TRAIN", "· Обучение")} {s.role_source_rows.train.length}</option>)}
      {runListStatus === "loaded" && matchingRuns.map(r => <option key={r.run_id} value={`run_id:${r.run_id}`}>{r.model_kind} · {r.run_id.slice(0,12)} {ui("· TRAIN", "· Обучение")} {r.split.train_count}</option>)}
    </select></label>
    {status === "loaded" && runListStatus === "loaded" && !splits.length && !matchingRuns.length && <p>{ui("No frozen TRAIN source. Save a split in Research Studio or complete a training run first.", "Нет сохранённой выборки TRAIN. Сохраните разбиение в Research Studio или завершите обучение модели.")}</p>}
    <Button view="outlined" disabled={!selected || busy} onClick={()=>setRequest(n=>n+1)} data-ruflex-action="dataset.statistics.read">{busy ? ui("Calculating…", "Расчёт…") : ui("Calculate TRAIN statistics", "Рассчитать статистику TRAIN")}</Button>
    {statsError && <p role="alert" className="error">{statsError}</p>}
    {result && <div data-testid="train-statistics-result" data-source={result.run_id ?? result.split_id ?? ""}>
      <p>{ui("TRAIN · n=", "Обучение · n=")}{result.row_count} · {ui("split", "разбиение")} <code>{result.split_identity.slice(0,16)}</code></p>
      <p className="property-description">{ui("Sample standard deviation (n−1). Numeric statistics exclude missing and infinite values. Undefined values are shown as —.", "Выборочное стандартное отклонение (n−1). Числовая статистика исключает пропуски и бесконечные значения. Неопределённые значения обозначены —.")}</p>
      <div className="data-table-wrap"><table className="data-table" data-testid="train-feature-statistics"><thead><tr>{[ui("Feature", "Признак"),ui("Type", "Тип"),ui("Missing", "Пропуски"),ui("Infinite", "Бесконечные"),"n",ui("Unique", "Уникальных"),ui("Mean", "Среднее"),"SD", "Min", "Q1",ui("Median", "Медиана"),"Q3","Max"].map(t=><th key={t}>{t}</th>)}</tr></thead><tbody>{result.features.map(f=><tr key={f.name}><td>{f.name}</td><td>{f.dtype}</td><td>{f.missing_count}</td><td>{f.nonfinite_count}</td><td>{f.observed_count}</td><td>{f.unique_count}</td>{[f.mean,f.std,f.minimum,f.q1,f.median,f.q3,f.maximum].map((v,i)=><td key={i}>{format(v)}</td>)}</tr>)}</tbody></table></div>
      <h3>{ui("Pearson correlation matrix", "Корреляционная матрица Пирсона")}</h3><p>{ui("Pairwise complete numeric feature values. Each cell contains r and its sample count; constant or insufficient pairs are undefined.", "Только совместно наблюдаемые числовые признаки. В ячейке коэффициент r и количество пар; для констант и недостатка пар — неопределённое значение.")}</p>
      {!result.numeric_columns.length ? <p>{ui("No numeric features", "Нет числовых признаков")}</p> : <div className="data-table-wrap"><table className="data-table" data-testid="train-correlation-matrix"><thead><tr><th>r / n</th>{result.numeric_columns.map(c=><th key={c}>{c}</th>)}</tr></thead><tbody>{result.numeric_columns.map((c,i)=><tr key={c}><th scope="row">{c}</th>{result.correlation[i].map((v,j)=><td key={j} title={`n=${result.pair_counts[i][j]}`} style={v===null?undefined:{backgroundColor:v<0?`rgba(178,95,55,${.12+.3*Math.abs(v)})`:`rgba(54,79,212,${.12+.3*Math.abs(v)})`}}>{format(v)} <small>(n={result.pair_counts[i][j]})</small></td>)}</tr>)}</tbody></table></div>}
      <details><summary>{ui("Statistics provenance", "Происхождение статистики")}</summary><p>{ui("Dataset SHA-256:", "SHA-256 набора данных:")} <code>{result.dataset_artifact_sha256}</code></p><p>{ui("TRAIN identity:", "Идентификатор обучающей выборки:")} <code>{result.train_identity_hash}</code></p><p>{ui("Split:", "Разбиение:")} <code>{result.split_identity}</code></p>{result.run_id && <p>{ui("Run:", "Запуск:")} <code>{result.run_id}</code></p>}</details>
    </div>}
  </details>;
}
