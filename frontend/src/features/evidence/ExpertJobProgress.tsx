import { useEffect, useRef, useState } from "react";
import { ExpertFineTuneConfig, ProductJob, studioApi } from "../../api";
import { Button } from "../../components/StudioPrimitives";
import { ui, uiStatus } from "../../design/language";

type Expected = {revision: string | null; epochs?: number; config?: ExpertFineTuneConfig};

const integer = (value: unknown, min: number, max: number) =>
  typeof value === "number" && Number.isInteger(value) && value >= min && value <= max;
function sameConfig(a: unknown, b: ExpertFineTuneConfig) {
  const config = a as Partial<ExpertFineTuneConfig> | null;
  return config?.learning_rate === b.learning_rate && config?.batch_size === b.batch_size && config?.patience === b.patience;
}

export function checkExpertJob(job: ProductJob, id: string, run: string, expected?: Expected) {
  const invalid = () => new Error(ui("Invalid fine-tuning receipt.", "Запись задачи дообучения не прошла проверку."));
  if (job?.job_id !== id || job.kind !== "expert_fine_tune" || job.request?.run_id !== run ||
      !(job.request.revision_id === null || (typeof job.request.revision_id === "string" && job.request.revision_id)) ||
      !integer(job.request.epochs, 1, 100) || !["queued", "running", "failed", "cancelled", "succeeded"].includes(job.status) ||
      (job.status === "succeeded" && !job.output?.revision_id) ||
      (expected && (expected.revision !== job.request.revision_id || expected.epochs !== job.request.epochs ||
        (expected.config && !sameConfig(job.request.config, expected.config))))) throw invalid();
  const p = job.expert_training_progress;
  if (p == null) return;
  const config = p.effective_config;
  if (p.requested_epochs !== job.request.epochs || !Array.isArray(p.history) ||
      p.history.length !== p.completed_epochs || !integer(p.completed_epochs, 0, p.requested_epochs) ||
      !config || !Number.isFinite(config.learning_rate) || config.learning_rate <= 0 || config.learning_rate > 1 ||
      !integer(config.batch_size, 1, 100000) || !(config.patience === null || integer(config.patience, 1, 2000)) ||
      !sameConfig(job.request.config, config)) throw invalid();
  let best = 0;
  for (const [i, row] of p.history.entries()) {
    if (!row || row.epoch !== i + 1 || !Number.isFinite(row.train_loss) || !Number.isFinite(row.validation_loss) ||
        !integer(row.best_epoch, 1, row.epoch) || (row.best_epoch !== best && row.best_epoch !== row.epoch)) throw invalid();
    best = row.best_epoch;
  }
  if (p.best_epoch !== best || (job.status === "queued" && p.completed_epochs !== 0)) throw invalid();
  if (job.status === "succeeded") {
    if (!best || !p.summary || p.summary.epochs_ran !== p.completed_epochs || p.summary.best_epoch !== best ||
        !Number.isFinite(p.summary.validation_loss) || !sameConfig(p.summary, config)) throw invalid();
  } else if (p.summary != null) throw invalid();
}

export function ExpertJobProgress({job}: {job: ProductJob}) {
  const p = job.expert_training_progress;
  return <section data-testid="expert-job-progress">
    <h4>{ui("Fine-tuning job", "Задача дообучения")}</h4>
    <p role="status">{uiStatus(job.status.toUpperCase())}
      {job.status === "succeeded" && <> · {ui("Published version", "Опубликована версия")} {job.output.revision_id}</>}
      {job.status === "running" && p && p.completed_epochs === p.requested_epochs &&
        <> · {ui("Awaiting publication", "Ожидание публикации версии")}</>}
      {job.status === "running" && job.request.cancel_requested === true &&
        <> · {ui("Cancellation requested", "Запрошена отмена")}</>}
    </p>
    <p>ID {job.job_id} · {ui("Requested model", "Запрошенная модель")} {job.request.revision_id === null
      ? ui("Original model", "Исходная модель") : String(job.request.revision_id)}</p>
    {job.error && <p>{job.error}</p>}
    {p == null ? <>
      <p>{ui("Epoch history was not recorded for this job.", "Для этой задачи история эпох не записывалась.")}</p>
      <p>{ui("Requested epochs", "Запрошено эпох")} {String(job.request.epochs)}
        {job.request.config ? " · " + JSON.stringify(job.request.config) : ""}</p>
    </> : <>
      <p>{ui("Completed epochs", "Выполнено эпох")} <strong>{p.completed_epochs} / {p.requested_epochs}</strong>
        {job.status === "succeeded" && p.completed_epochs < p.requested_epochs &&
          <> · {ui("Early stopping", "Досрочная остановка")}</>}</p>
      <p>{ui("Effective settings", "Фактические настройки")} · LR {p.effective_config.learning_rate} · {ui("batch size", "размер пакета")} {p.effective_config.batch_size}
        {" · "}{ui("patience", "терпение")} {p.effective_config.patience ?? ui("disabled", "отключено")}</p>
      <p>{ui("Best epoch", "Лучшая эпоха")} {p.best_epoch || "—"}</p>
      {p.history.length > 0 && <ol className="expert-epoch-history" aria-label={ui("Epoch losses", "Потери по эпохам")}>
        {p.history.map(row => <li key={row.epoch}>{ui("Epoch", "Эпоха")} {row.epoch}
          {" · TRAIN "}{row.train_loss}{" · VALIDATION "}{row.validation_loss}</li>)}
      </ol>}
      {p.summary && <p>{ui("Saved checkpoint", "Сохранённая контрольная точка")} · {ui("epoch", "эпоха")} {p.summary.best_epoch}
        {" · VALIDATION "}{p.summary.validation_loss}</p>}
    </>}
  </section>;
}

// An explicit GET also works in a fresh tab, where there is no in-flight request to recover.
export function SavedExpertJob({session, run, suggestedId}: {session: string; run: string; suggestedId: string}) {
  const [enteredId, setId] = useState<string>();
  const id = enteredId ?? suggestedId;
  const [result, setResult] = useState<ProductJob>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const generation = useRef(0);
  useEffect(() => () => {generation.current++;}, []);
  async function inspect() {
    const token = ++generation.current;
    setId(id);
    setBusy(true); setResult(undefined); setError("");
    try {
      const value = await studioApi.expertJob(session, run, id.trim());
      if (token !== generation.current) return;
      checkExpertJob(value, id.trim(), run);
      setResult(value);
    } catch (failure) {
      if (token === generation.current) setError(String(failure));
    } finally {
      if (token === generation.current) setBusy(false);
    }
  }
  return <details data-testid="expert-saved-job">
    <summary>{ui("Saved job history", "История сохранённой задачи")}</summary>
    <label>{ui("Fine-tuning job ID", "ID задачи дообучения")}
      <input value={id} data-ruflex-action="expert_rules.history_job_id" onChange={event => {
        generation.current++; setId(event.target.value); setResult(undefined); setError(""); setBusy(false);
      }} /></label>
    <Button type="button" data-ruflex-action="expert_rules.inspect_job" disabled={busy || !id.trim()} onClick={() => void inspect()}>
      {ui("Show saved progress", "Показать сохранённый прогресс")}</Button>
    {result && <ExpertJobProgress job={result} />}
    {error && <p role="alert">{error}</p>}
  </details>;
}
