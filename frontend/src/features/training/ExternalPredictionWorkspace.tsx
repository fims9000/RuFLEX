import { HistoricalResultPlots } from "./HistoricalResultPlots";
import type { StudioTheme } from "../../design/tokens";
import { useEffect, useRef, useState } from "react";
import { Button } from "@gravity-ui/uikit";
import { ExternalPredictionReceipt, ExternalPredictionSummary, ProjectSummary, studioApi, TrainingRun } from "../../api";
import { ui, uiMetric } from "../../design/language";
import { formatEvidenceNumber } from "./formatEvidenceNumber";

const MAX_FILE_BYTES = 5_000_000;
const PAGE_SIZE = 100;

type Props = {
  project: ProjectSummary;
  theme: StudioTheme;
  runs: TrainingRun[];
  runListStatus: "idle" | "loading" | "loaded" | "error";
  runListError: string | null;
  onRetryRunList: () => void;
  onSaved: () => void;
};

export function ExternalPredictionWorkspace({ project, theme, runs, runListStatus, runListError, onRetryRunList, onSaved }: Props) {
  const [runId, setRunId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ExternalPredictionReceipt | null>(null);
  const [history, setHistory] = useState<ExternalPredictionSummary[]>([]);
  const [historyState, setHistoryState] = useState<"loading" | "loaded" | "error">("loading");
  const [historyError, setHistoryError] = useState("");
  const [historyReload, setHistoryReload] = useState(0);
  const [error, setError] = useState("");
  const [page, setPage] = useState(0);
  const mounted = useRef(false);
  const inFlight = useRef(false);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  useEffect(() => {
    let current = true;
    setHistoryState("loading");
    setHistoryError("");
    studioApi.listExternalPredictions(project.session_id).then((items) => {
      if (current) { setHistory(items); setHistoryState("loaded"); }
    }).catch((reason: unknown) => {
      if (current) { setHistoryState("error"); setHistoryError(reason instanceof Error ? reason.message : String(reason)); }
    });
    return () => { current = false; };
  }, [project.session_id, historyReload]);
  const run = runs.find((item) => item.run_id === runId);
  const compatible = !!run?.preprocessing_artifact_sha256 && !!run.transform_pipeline_id && !!run.dataset_fingerprint && !!run.split.split_identity;
  const fail = (reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason));

  async function execute() {
    if (inFlight.current || project.read_only || runListStatus !== "loaded" || !compatible || !file || !confirmed) return;
    inFlight.current = true; setBusy(true); setError(""); setResult(null); setPage(0);
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (!mounted.current) return;
      let binary = "";
      for (const byte of bytes) binary += String.fromCharCode(byte);
      const saved = await studioApi.runExternalPrediction(project.session_id, runId, file.name, btoa(binary));
      if (!mounted.current) return;
      setResult(saved); setHistoryReload((n) => n + 1); onSaved();
    } catch (reason) { if (mounted.current) { fail(reason); setHistoryReload((n) => n + 1); } }
    finally { inFlight.current = false; if (mounted.current) setBusy(false); }
  }

  async function openSaved(digest: string) {
    if (inFlight.current || !digest) return;
    inFlight.current = true; setBusy(true); setResult(null); setError(""); setPage(0);
    try {
      const saved = await studioApi.getExternalPrediction(project.session_id, digest);
      if (mounted.current) setResult(saved);
    } catch (reason) { if (mounted.current) fail(reason); }
    finally { inFlight.current = false; if (mounted.current) setBusy(false); }
  }

  async function download() {
    if (!result || inFlight.current) return;
    inFlight.current = true; setBusy(true); setError("");
    try {
      const blob = await studioApi.downloadExternalPrediction(project.session_id, result.artifact_sha256);
      if (!mounted.current) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a"); link.href = url; link.download = `external-prediction-${result.result.prediction_id}.csv`;
      link.click(); setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (reason) { if (mounted.current) fail(reason); }
    finally { inFlight.current = false; if (mounted.current) setBusy(false); }
  }

  return <section className="comparison-card mint-external" id="mint-external" tabIndex={-1} data-testid="external-prediction-workspace">
    <details>
      <summary><strong>{ui("Apply saved model to new data", "Применить сохранённую модель к новым данным")}</strong></summary>
      <p>{ui("External inference only. Choose a saved training run and upload CSV/XLSX. Training, validation and final TEST remain unchanged.", "Внешний прогноз без обучения. Выберите сохранённый запуск и загрузите CSV/XLSX. Обучение, валидация и итоговый TEST не изменяются.")}</p>
      {project.read_only && <p role="status">{ui("Read-only project: saved forecasts can be viewed and downloaded; new results cannot be persisted.", "Проект только для чтения: сохранённые прогнозы доступны, новые расчёты не сохраняются.")}</p>}
      {runListStatus === "error" && <div role="alert" className="error">{runListError}<Button view="outlined" onClick={onRetryRunList}>{ui("Retry saved models", "Повторить загрузку моделей")}</Button></div>}
      {runListStatus !== "loaded" && runListStatus !== "error" && <p role="status">{ui("Loading saved models…", "Загрузка сохранённых моделей…")}</p>}
      {runListStatus === "loaded" && !runs.length && <p>{ui("No saved training runs.", "Нет сохранённых обученных моделей.")}</p>}
      <label className="field-label">{ui("Saved model", "Сохранённая модель")}
        <select aria-label={ui("External prediction model", "Модель для внешнего прогноза")} value={runId} disabled={busy || project.read_only || runListStatus !== "loaded"} onChange={(event) => { setRunId(event.target.value); setResult(null); setError(""); setConfirmed(false); }}>
          <option value="">{ui("Choose a saved run", "Выберите сохранённый запуск")}</option>
          {runs.map((item) => <option key={item.run_id} value={item.run_id}>{item.model_kind} · {item.run_id.slice(0, 12)} · {new Date(item.created_at).toLocaleString()}</option>)}
        </select>
      </label>
      {run && <div className="property-description"><p>{ui("Required feature order:", "Обязательный порядок признаков:")} {run.feature_columns.join(", ")}</p><p>{ui("Optional target:", "Необязательный целевой столбец:")} {run.target}. {ui("Other columns are rejected. Missing features use saved imputation; new categories use the saved unknown code.", "Лишние столбцы не допускаются. Пропуски заполняются сохранёнными значениями; новые категории получают сохранённый код неизвестной категории.")}</p>{!compatible && <p role="alert">{ui("This run has no complete frozen preprocessing binding.", "У этого запуска отсутствует полная сохранённая предобработка.")}</p>}</div>}
      <label className="field-label">{ui("New CSV/XLSX file", "Новый файл CSV/XLSX")}
        <input type="file" accept=".csv,.xlsx" aria-label={ui("External data file", "Файл внешних данных")} disabled={busy || project.read_only || !compatible} onChange={(event) => {
          const selected = event.target.files?.[0] ?? null; setResult(null); setError(""); setConfirmed(false);
          if (selected && (selected.size > MAX_FILE_BYTES || !/\.(csv|xlsx)$/i.test(selected.name))) { setFile(null); event.target.value = ""; setError(ui("Choose CSV/XLSX up to 5 MB.", "Выберите CSV/XLSX размером до 5 МБ.")); }
          else setFile(selected);
        }}/>
      </label>
      <label className="comparison-choice"><input type="checkbox" checked={confirmed} disabled={busy || project.read_only || !file || !compatible} onChange={(event) => setConfirmed(event.target.checked)}/>{ui("I confirm this is new external data, not the original training/validation/TEST partition.", "Подтверждаю, что это новые внешние данные, а не исходная выборка TRAIN, VALIDATION или TEST.")}</label>
      <Button view="action" disabled={busy || project.read_only || runListStatus !== "loaded" || !compatible || !file || !confirmed} onClick={execute} data-ruflex-action="external_prediction.run">{busy ? ui("Working…", "Выполняется…") : ui("Predict without training", "Рассчитать прогноз без обучения")}</Button>
      <p className="property-description">{ui("Up to 10,000 rows; the first Excel sheet is used. If a response is interrupted, inspect saved forecasts before rerunning.", "До 10 000 строк; используется первый лист Excel. При прерывании ответа проверьте историю прогнозов перед повтором.")}</p>
      <div className="field-label">
        {ui("Saved external forecasts", "Сохранённые внешние прогнозы")}
        {historyState === "loading" && <span role="status">{ui("Loading history…", "Загрузка истории…")}</span>}
        {historyState === "error" && <div className="error" role="alert">{historyError}<Button view="outlined" onClick={() => setHistoryReload((n) => n+1)}>{ui("Retry history", "Повторить загрузку истории")}</Button></div>}
        {historyState === "loaded" && <select aria-label={ui("Open saved external forecast", "Открыть сохранённый внешний прогноз")} disabled={busy || !history.length} value={result?.artifact_sha256 ?? ""} onChange={(event) => { if (event.target.value) void openSaved(event.target.value); }} data-ruflex-action="external_prediction.open"><option value="">{history.length ? ui("Select a saved forecast", "Выберите сохранённый прогноз") : ui("No saved forecasts", "Нет сохранённых прогнозов")}</option>{history.map((item) => <option key={item.artifact_sha256} value={item.artifact_sha256}>{item.input_filename} · {item.model_kind} · {item.prediction_id.slice(0, 12)}</option>)}</select>}
      </div>
      {busy && <p role="status" data-testid="external-prediction-busy">{ui("The request is running; the model is not being trained.", "Запрос выполняется; модель не обучается.")}</p>}
      {error && <p className="error" role="alert" data-testid="external-prediction-error">{error}</p>}
      {result && <div className="trace-card" data-testid="external-prediction-result" data-result-sha={result.artifact_sha256} data-run-id={result.result.run_id}>
        <h3>{ui("External forecast saved", "Внешний прогноз сохранён")}</h3>
        <p>{result.result.input_filename} · {result.result.model_kind} · {result.result.row_count} {ui("rows", "строк")} · {result.result.labelled_count} {ui("with known truth", "с истинными значениями")}</p>
        <p>{ui("External data metrics only; not scientific validation or final TEST. Binary threshold is 0.5 without calibration.", "Метрики только внешних данных, не валидация и не итоговый TEST. Для бинарной задачи используется порог 0,5 без калибровки.")}</p>
        {!!Object.keys(result.result.metrics).length ? <div className="metric-grid" data-testid="external-prediction-metrics">{Object.entries(result.result.metrics).map(([name, value]) => <div className="metric-card" key={name}><span>{uiMetric(name)}</span><strong>{formatEvidenceNumber(value)}</strong><small>{ui("external data", "внешние данные")}</small></div>)}</div> : <p data-testid="external-prediction-no-metrics">{ui("No known target values; metrics are not calculated.", "Нет истинных значений цели; метрики не рассчитаны.")}</p>}
        <div className="data-table-wrap"><table className="data-table"><thead><tr><th>{ui("Row", "Строка")}</th><th>{ui("Prediction", "Прогноз")}</th>{result.result.task === "binary_classification" && <th>{ui("Probability", "Вероятность")}</th>}{result.result.has_target && <th>{ui("Truth", "Факт")}</th>}</tr></thead><tbody>{result.result.rows.slice(page*PAGE_SIZE, (page+1)*PAGE_SIZE).map((row) => <tr key={row.row}><td>{row.row}</td><td>{formatEvidenceNumber(row.prediction)}</td>{result.result.task === "binary_classification" && <td>{row.probability === null ? "—" : formatEvidenceNumber(row.probability)}</td>}{result.result.has_target && <td>{row.truth === null ? "—" : formatEvidenceNumber(row.truth)}</td>}</tr>)}</tbody></table></div>
        <div className="toolbar-actions"><Button view="outlined" disabled={page === 0} onClick={() => setPage((n) => n-1)}>{ui("Previous rows", "Предыдущие строки")}</Button><span>{page*PAGE_SIZE+1}–{Math.min((page+1)*PAGE_SIZE, result.result.row_count)} / {result.result.row_count}</span><Button view="outlined" disabled={(page+1)*PAGE_SIZE >= result.result.row_count} onClick={() => setPage((n) => n+1)}>{ui("Next rows", "Следующие строки")}</Button></div>
        <HistoricalResultPlots key={result.artifact_sha256} rows={result.result.rows.map(row=>({index:row.row,truth:row.truth,prediction:row.prediction,probability:row.probability}))} classification={result.result.task === "binary_classification"} external source={`${ui("EXTERNAL", "ВНЕШНИЕ ДАННЫЕ")} · ${result.result.input_filename} · ${result.result.model_kind} · ${result.result.run_id} · ${result.result.prediction_id}`} theme={theme}/>
        <Button view="outlined" disabled={busy} onClick={download} data-ruflex-action="external_prediction.download">{ui("Download predictions CSV", "Скачать прогнозы CSV")}</Button>
        <details><summary>{ui("Result provenance", "Происхождение результата")}</summary><dl className="property-list"><dt>{ui("Run ID", "Запуск")}</dt><dd className="mono">{result.result.run_id}</dd><dt>{ui("Model SHA-256", "SHA-256 модели")}</dt><dd className="mono">{result.result.model_artifact_sha256}</dd><dt>{ui("Preprocessing SHA-256", "SHA-256 предобработки")}</dt><dd className="mono">{result.result.preprocessing_artifact_sha256}</dd><dt>{ui("Input SHA-256", "SHA-256 файла")}</dt><dd className="mono">{result.result.input_sha256}</dd><dt>{ui("Result SHA-256", "SHA-256 результата")}</dt><dd className="mono">{result.artifact_sha256}</dd><dt>{ui("Adapter", "Адаптер")}</dt><dd>{result.result.adapter_identity}</dd><dt>{ui("Missing features", "Пропуски признаков")}</dt><dd>{JSON.stringify(result.result.missing_feature_counts)}</dd><dt>{ui("Unknown categories", "Неизвестные категории")}</dt><dd>{JSON.stringify(result.result.unknown_category_counts)}</dd></dl></details>
      </div>}
    </details>
  </section>;
}
