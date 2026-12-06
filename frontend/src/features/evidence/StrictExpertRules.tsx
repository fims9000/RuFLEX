import { FormEvent, useEffect, useRef, useState } from "react";
import { NativeDraft, NativePreview, ExpertBatch, ExpertFineTuneConfig, ExpertHistory, ExpertInference, ExpertRevision, ExpertRule, ProductApiError, ProductJob, ProjectSummary, studioApi, TrainingRun } from "../../api";
import { Button } from "../../components/StudioPrimitives";
import { ui } from "../../design/language";

import { ExpertBatchResult, downloadExpertBlob } from "./ExpertBatchResult";
import "./strict-expert-rules.css";
import { checkExpertJob, ExpertJobProgress, SavedExpertJob } from "./ExpertJobProgress";
import { matchesNativeCommit, nativeParameterLabel, NativeParameterEditor } from "./NativeParameterEditor";
import { NativeTrainedRules } from "./NativeTrainedRules";
import { ExpertRevisionComparison } from "./ExpertRevisionComparison";

type RuleDraft = Omit<ExpertRule, "threshold" | "value"> & { threshold: string; value: string };
type PendingAction = {
  id: string; kind: "native_parameter_edit" | "save" | "predict" | "fine-tune" | "csv" | "validation";
  revision: string | null; generation: number;
  rules?: ExpertRule[]; inputs?: Record<string, number>; epochs?: number;
  csv?: string; config?: ExpertFineTuneConfig; native?: {draft: NativeDraft; preview: NativePreview};
};

type FineTuneDraft = {epochs: string; learning_rate: string; batch_size: string; patience: string};

function inheritedFineTuneSettings(run: TrainingRun, revisions: ExpertRevision[], selected: string | undefined) {
  // Bounds-only descendants retain the last trained model and its settings.
  const visited = new Set<string>();
  let revision = revisions.find(item => item.revision_id === selected);
  while (revision && !visited.has(revision.revision_id)) {
    visited.add(revision.revision_id);
    const config = revision.fine_tuning_config ?? revision.fine_tuning_summary;
    if (config && revision.fine_tuning_epochs != null) {
      return {source: revision.revision_id, draft: {
        epochs: String(revision.fine_tuning_epochs), learning_rate: String(config.learning_rate),
        batch_size: String(config.batch_size ?? run.batch_size), patience: config.patience == null ? "" : String(config.patience),
      }};
    }
    revision = revisions.find(item => item.revision_id === revision?.parent_revision_id);
  }
  return {source: null, draft: {epochs: "1", learning_rate: String(run.learning_rate),
    batch_size: String(run.batch_size), patience: run.patience == null ? "" : String(run.patience)}};
}

function parseFineTuneSettings(draft: FineTuneDraft) {
  const epochs = Number(draft.epochs), learning_rate = Number(draft.learning_rate), batch_size = Number(draft.batch_size);
  const patience = draft.patience.trim() === "" ? null : Number(draft.patience);
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 100 ||
      !Number.isFinite(learning_rate) || learning_rate <= 0 || learning_rate > 1 ||
      !Number.isInteger(batch_size) || batch_size < 1 || batch_size > 100000 ||
      (patience !== null && (!Number.isInteger(patience) || patience < 1 || patience > 2000))) return null;
  return {epochs, config: {learning_rate, batch_size, patience}};
}

export function StrictExpertRules({ project, run }: { project: ProjectSummary; run: TrainingRun }) {
  return <StrictExpertRulesForRun key={`${project.project_id}:${project.session_id}:${run.run_id}:${project.read_only}`} project={project} run={run} />;
}

function StrictExpertRulesForRun({ project, run }: { project: ProjectSummary; run: TrainingRun }) {
  const session = project.session_id;
  const runId = run.run_id;
  const [history, setHistory] = useState<ExpertHistory>();
  // Undefined is unresolved/missing; the empty option is explicitly the original model.
  const [selected, setSelected] = useState<string>();
  const [draft, setDraft] = useState<RuleDraft[]>([]);
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [inference, setInference] = useState<ExpertInference>();
  const inferenceGeneration = useRef(0);
  const [fineTuneOverrides, setFineTuneOverrides] = useState<Partial<FineTuneDraft>>({});
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [savedNative, setSavedNative] = useState<ExpertRevision>();
  const [pending, setPending] = useState<PendingAction>();
  const [job, setJob] = useState<ProductJob>();
  const [pollError, setPollError] = useState("");
  const [csvText, setCSVText] = useState("");
  const [batches, setBatches] = useState<ExpertBatch[]>([]);
  const [batchId, setBatchId] = useState("");
  const [packageReport, setPackageReport] = useState("");
  const [fileReading, setFileReading] = useState(false);
  const csvGeneration = useRef(0);
  const csvReading = useRef(false);
  const jobControlLock = useRef(false);
  const [jobControlBusy, setJobControlBusy] = useState(false);
  const selectedRevision = history?.revisions.find(item => item.revision_id === selected);
  const selectionReady = Boolean(history) && (selected === "" || Boolean(selectedRevision));
  const revisionId = selected === "" ? null : selectedRevision?.revision_id;
  const selectedParent = history?.revisions.find(item => item.revision_id === selectedRevision?.parent_revision_id);
  const inheritedFineTune = inheritedFineTuneSettings(run, history?.revisions ?? [], selected);
  const fineTuneDraft: FineTuneDraft = {...inheritedFineTune.draft, ...fineTuneOverrides};
  const fineTuneRequest = parseFineTuneSettings(fineTuneDraft);
  const draftDirty = JSON.stringify(draft) !== JSON.stringify(selectedRevision?.rules.map(rule => ({...rule, threshold: String(rule.threshold), value: String(rule.value)})) ?? []);
  const shownBatch = batches.find(item => item.batch_id === batchId);
  const jobStorageKey = `ruflex.expert.job:${project.project_id}:${runId}`;
  const lastJobKey = `ruflex.expert.last-job:${project.project_id}:${runId}`;
  const actionLock = useRef(false);
  const generation = useRef(0);
  const mounted = useRef(true);
  const storageKey = `ruflex.expert.pending:${project.project_id}:${runId}`;
  const pollGeneration = useRef(0);
  const [trackedJob, setTrackedJob] = useState<{id: string; generation: number; expected?: PendingAction} | undefined>(() => {
    const stored = sessionStorage.getItem(jobStorageKey);
    if (!stored) return undefined;
    let id = stored;
    let expected: PendingAction | undefined;
    try {
      // Older active markers contain only the request UUID.
      const frozen = stored.startsWith("{") ? JSON.parse(stored) : undefined;
      if (frozen) id = frozen.id;
      const saved = frozen ?? JSON.parse(sessionStorage.getItem(storageKey) ?? "null");
      if (saved?.kind === "fine-tune" && saved.id === id) expected = saved;
    } catch { /* Hydration reports an unreadable saved request. */ }
    return {id, generation: 0, expected};
  });
  const historyReady = Boolean(history);
  const jobActive = Boolean(trackedJob) || Boolean(sessionStorage.getItem(jobStorageKey))
    || job?.status === "queued" || job?.status === "running";
  const canEdit = selectionReady && !project.read_only;
  const canWrite = canEdit && !busy && !pending && !jobActive && !fileReading;

  function select(revision?: ExpertRevision) {
    generation.current += 1;
    inferenceGeneration.current += 1;
    setInference(undefined);
    setSelected(revision?.revision_id ?? "");
    setFineTuneOverrides({});
    setDraft(revision?.rules.map(rule => ({
      ...rule, threshold: String(rule.threshold), value: String(rule.value),
    })) ?? []);
  }

  useEffect(() => {
    let active = true;
    mounted.current = true;
    try {
      const saved = sessionStorage.getItem(storageKey);
      if (saved) {
        const action = JSON.parse(saved) as PendingAction;
        if (action.revision !== null && (typeof action.revision !== "string" || !action.revision)) {
          throw new Error("Saved request has no explicit model selection.");
        }
        setPending(action);
      }
    } catch { setError(ui("Saved request could not be read.", "Не удалось прочитать сохранённый запрос.")); }
    studioApi.expertHistory(session, runId).then(result => {
      if (!active) return;
      setHistory(result);
      const key = `ruflex.expert.open:${project.project_id}:${runId}`;
      const receipt = sessionStorage.getItem(key);
      if (!receipt) select();
      if (receipt) {
        try {
          const target = JSON.parse(receipt) as {revision_id: string | null; batch_id: string | null};
          const revision = result.revisions.find(item => item.revision_id === target.revision_id);
          if (target.revision_id !== null && !revision) throw new Error("Сохранённая экспертная версия недоступна.");
          select(revision);
          if (target.batch_id) setBatchId(target.batch_id);
          sessionStorage.removeItem(key);
        } catch (failure) { setError(String(failure)); setSelected(undefined); }
      }
    }).catch(failure => {
      if (active) setError(String(failure.message));
    });
    studioApi.expertBatches(session, runId).then(result => {
      if (active) setBatches(result);
    }).catch(failure => { if (active) setError(String(failure)); });
    return () => { active = false; mounted.current = false; };
  }, [session, runId]);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    // Complete initial history hydration before refreshing it from any recovered job.
    if (!trackedJob || !historyReady) return;
    const {id, generation: pollToken, expected} = trackedJob;
    const current = () => active && pollToken === pollGeneration.current;
    async function poll() {
      try {
        const result = await studioApi.expertJob(session, runId, id);
        if (!current()) return;
        checkExpertJob(result, id, runId, expected);
        if (result.status === "queued" || result.status === "running") {
          setPollError("");
          setJob(result);
          timer = setTimeout(poll, 700);
        } else {
          // Keep writes blocked until the terminal job's child has been hydrated.
          const saved = await studioApi.expertHistory(session, runId);
          if (current()) {
            if (result.status === "succeeded" && !saved.revisions.some(item => item.revision_id === result.output.revision_id &&
                item.source_run_id === runId && item.parent_revision_id === result.request.revision_id)) {
              throw new Error(ui("Completed job version is unavailable.", "Версия завершённой задачи недоступна."));
            }
            setPollError("");
            setHistory(saved);
            setJob(result);
            sessionStorage.setItem(lastJobKey, id);
            sessionStorage.removeItem(jobStorageKey);
            setTrackedJob(undefined);
            window.dispatchEvent(new CustomEvent("ruflex:expert-evidence-updated", {detail: {session_id: session}}));
            // Auto-select only for the request still bound to the unchanged draft.
            if (result.status === "succeeded" && jobDraft.current === generation.current) {
              const child = saved.revisions.find(item => item.revision_id === result.output.revision_id);
              if (child) select(child);
            }
          }
        }
      } catch (failure) {
        if (current()) { setPollError(String(failure)); timer = setTimeout(poll, 2500); }
      }
    }
    void poll();
    return () => { active = false; clearTimeout(timer); };
  }, [session, runId, trackedJob, historyReady]);
  const jobDraft = useRef<number | undefined>(undefined);

  async function perform(action: PendingAction, selectWhenDone = false) {
    if (actionLock.current || project.read_only || !history || action.revision === undefined || (action.kind === "csv" && csvReading.current)) return;
    actionLock.current = true;
    setBusy(true);
    setError("");
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(action));
      setPending(action);
      if (action.kind === "csv" || action.kind === "validation") {
        const result = action.kind === "csv"
          ? await studioApi.predictExpertCSV(session, runId, action.revision, action.csv!, action.id)
          : await studioApi.evaluateExpertValidation(session, runId, action.revision!, action.id);
        if (mounted.current) {
          setBatches(current => [result, ...current.filter(item => item.batch_id !== result.batch_id)]);
          setBatchId(result.batch_id);
        }
      } else if (action.kind === "native_parameter_edit") {
        const frozen = action.native;
        if (!frozen || frozen.draft.binding.source_run_id !== runId || frozen.draft.binding.revision_id !== action.revision)
          throw Error(ui("Invalid saved native request.", "Нарушена привязка сохранённого запроса."));
        const result = await studioApi.commitNativeParameters(session, runId, frozen.draft, action.id);
        if (!matchesNativeCommit(result, frozen.draft, frozen.preview, action.id))
          throw Error(ui("Native commit receipt mismatch.", "Ответ сохранения не соответствует отправленному черновику."));
        if (mounted.current) {
          setHistory(current => current && ({...current, revisions: [result, ...current.revisions.filter(r => r.revision_id !== result.revision_id)]}));
          setSavedNative(result);
        }
      } else if (action.kind === "predict") {
        const result = await studioApi.predictWithExpertRules(session, runId, action.inputs!, action.revision, action.id);
        if (mounted.current) setHistory(current => current && ({ ...current,
          predictions: [result, ...current.predictions.filter(item => item.prediction_id !== result.prediction_id)] }));
      } else if (action.kind === "fine-tune") {
        ++pollGeneration.current;
        setTrackedJob(undefined);
        setPollError("");
        setJob(undefined);
        sessionStorage.setItem(jobStorageKey, JSON.stringify(action));
        // Recovery may belong to an older mount or draft; never auto-select it.
        jobDraft.current = selectWhenDone && !draftDirty ? action.generation : undefined;
        const result = await studioApi.startExpertJob(session, runId, action.revision, action.epochs!, action.id, action.config);
        if (mounted.current) {
          checkExpertJob(result, action.id, runId, action);
          if (result.status === "queued" || result.status === "running") setJob(result);
          setTrackedJob({id: action.id, generation: ++pollGeneration.current, expected: action});
        }
      } else {
        const result = await studioApi.saveExpertRules(session, runId, action.rules!, action.revision, action.id);
        if (mounted.current) {
          setHistory(current => current && ({ ...current,
            revisions: [result, ...current.revisions.filter(item => item.revision_id !== result.revision_id)] }));
          if (generation.current === action.generation) select(result);
        }
      }
      if (mounted.current) {
        window.dispatchEvent(new CustomEvent("ruflex:expert-evidence-updated", {detail: {session_id: session}}));
        sessionStorage.removeItem(storageKey);
        setPending(undefined);
      }
    } catch (failure) {
      if (mounted.current && failure instanceof ProductApiError && [400, 403, 404, 422].includes(failure.status)) {
        sessionStorage.removeItem(storageKey);
        if (action.kind === "fine-tune") {
          sessionStorage.removeItem(jobStorageKey); ++pollGeneration.current; setTrackedJob(undefined);
        }
        if (mounted.current) setPending(undefined);
      }
      if (mounted.current) setError(failure instanceof Error ? failure.message : String(failure));
    } finally {
      actionLock.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  function updateFineTune(key: keyof FineTuneDraft, value: string) {
    generation.current += 1;
    setFineTuneOverrides(current => ({...current, [key]: value}));
  }

  function save(event: FormEvent) {
    event.preventDefault();
    if (pending || !canWrite || !draft.length || revisionId === undefined) return;
    const rules = draft.map(rule => ({ ...rule, threshold: Number(rule.threshold), value: Number(rule.value) }));
    void perform({id: crypto.randomUUID(), kind: "save", rules,
      revision: revisionId, generation: generation.current});
  }

  function predict(event: FormEvent) {
    event.preventDefault();
    if (!selectionReady || revisionId === undefined || actionLock.current ||
        run.feature_columns.some(feature => !inputs[feature]?.trim() || !Number.isFinite(Number(inputs[feature])))) return;
    const sample = Object.fromEntries(run.feature_columns.map(feature => [feature, Number(inputs[feature])]));
    if (project.read_only) {
      void infer(sample, revisionId);
    } else if (!pending && canWrite) {
      void perform({id: crypto.randomUUID(), kind: "predict", inputs: sample,
        revision: revisionId, generation: generation.current});
    }
  }

  async function infer(sample: Record<string, number>, revision: string | null) {
    if (actionLock.current) return;
    const token = ++inferenceGeneration.current;
    const expectedModel = revision === null ? run.model_artifact_sha256 : selectedRevision?.model_sha256;
    actionLock.current = true;
    setBusy(true); setError(""); setInference(undefined);
    try {
      const result = await studioApi.inferExpertModel(session, runId, sample, revision);
      if (!mounted.current || token !== inferenceGeneration.current) return;
      if (result.source_run_id !== runId || result.revision_id !== revision || result.model_sha256 !== expectedModel ||
          Object.keys(result.inputs).length !== Object.keys(sample).length ||
          Object.entries(sample).some(([key, value]) => result.inputs[key] !== value)) {
        throw new Error(ui("Inference binding mismatch.", "Прогноз не соответствует выбранной версии или входам."));
      }
      setInference(result);
    } catch (failure) {
      if (mounted.current && token === inferenceGeneration.current) setError(String(failure));
    } finally {
      actionLock.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  function updateRule(index: number, patch: Partial<RuleDraft>) {
    generation.current += 1;
    setDraft(current => current.map((rule, position) => position === index ? { ...rule, ...patch } : rule));
  }

  async function controlJob(action: "cancel" | "resume") {
    if (jobControlLock.current || project.read_only || !job) return;
    jobControlLock.current = true;
    setJobControlBusy(true);
    try {
      // Only the serial poll publishes snapshots. A delayed control response may be older.
      await studioApi.controlExpertJob(session, runId, job.job_id, action);
    } catch (failure) {
      if (mounted.current) setError(String(failure));
    } finally {
      jobControlLock.current = false;
      if (mounted.current) setJobControlBusy(false);
    }
  }

  async function readCSV(file?: File) {
    const token = ++csvGeneration.current;
    if (!file) { csvReading.current = false; setFileReading(false); return; }
    if (file.size > 2 * 1024 * 1024) {
      csvReading.current = false; setFileReading(false);
      setError(ui("CSV exceeds 2 MiB.", "CSV превышает 2 МиБ.")); return;
    }
    csvReading.current = true;
    setFileReading(true);
    try {
      const text = await file.text();
      if (mounted.current && token === csvGeneration.current) setCSVText(text);
    } catch (failure) {
      if (mounted.current && token === csvGeneration.current) setError(String(failure));
    } finally {
      if (mounted.current && token === csvGeneration.current) {
        csvReading.current = false; setFileReading(false);
      }
    }
  }

  return <section className="evidence-section strict-expert-rules" data-testid="strict-expert-rules">
    <h3>{ui("Continue training and forecast bounds", "Продолжение обучения и границы прогноза")}</h3>
    <p>{ui("Mandatory bounds are optional for training.", "Обязательные границы — дополнительный инструмент, а не условие дообучения.")}</p>
    {revisionId !== undefined && <NativeTrainedRules session={session} runId={runId} revision={revisionId}
      modelSha={selected ? selectedRevision?.model_sha256 : run.model_artifact_sha256}
      preprocessingSha={run.preprocessing_artifact_sha256}
      parentRevision={selectedRevision?.parent_revision_id}
      parentModelSha={selectedRevision?.parent_revision_id ? selectedParent?.model_sha256 : run.model_artifact_sha256} />}
    <ExpertRevisionComparison session={session} runId={runId} preprocessingSha={run.preprocessing_artifact_sha256}
      revisions={history?.revisions ?? []} />
    <p>{ui(
      "Forecasts and fine-tuning use the selected saved revision. Thresholds use the original feature units.",
      "Прогноз и дообучение используют выбранную сохранённую версию. Пороги задаются в исходных единицах признаков.",
    )}</p>
    {draftDirty && <p role="status">{ui("Unsaved draft. Forecasts and fine-tuning still use the selected saved revision.", "Черновик не сохранён. Прогноз и дообучение используют выбранную сохранённую версию.")}</p>}
    {savedNative && <p role="status" data-testid="native-saved-notice">{ui("Separate parameter version saved", "Сохранена отдельная версия параметров")} · {savedNative.revision_id.slice(0,8)}</p>}
    {selectedRevision?.audit && <section data-testid="native-saved-changes">
      <h4>{ui("Saved parameter changes", "Сохранённые правки параметров")}</h4>
      <ul>{selectedRevision.audit.edits.map(e => <li key={e.tensor_key + e.index.join(",")}>{nativeParameterLabel(e.tensor_key)} [{e.index.join(", ")}] · {e.raw_before} → {e.raw_after}</li>)}</ul>
    </section>}
    {selectedRevision && <details>
      <summary>{ui("Version and changes", "Версия и изменения")}</summary>
      <p>{ui("Source run", "Исходный запуск")}: {selectedRevision.source_run_id}</p>
      {selectedRevision.fine_tuning_config && <p>{ui("Effective configuration", "Фактическая конфигурация")}: {JSON.stringify(selectedRevision.fine_tuning_config)}</p>}
      {selectedRevision.audit && <details><summary>{ui("Native edit receipt", "Квитанция правки параметров")}</summary>
        <p>{ui("Technical origin", "Техническое происхождение")} · {selectedRevision.audit.producer}<br/>
          {ui("Request", "Запрос")} · {selectedRevision.audit.request_id}<br/>SHA-256 · {selectedRevision.audit.payload_sha256}</p>
        {selectedRevision.audit.edits.map(e => <p key={e.tensor_key + e.index}>{e.tensor_key}[{e.index.join(", ")}] · 0x{e.expected_before} → 0x{e.after_bits}</p>)}</details>}
      <p>{ui("Version ID", "Идентификатор версии")}: {selectedRevision.revision_id}</p>
      <p>{ui("Parent", "Родитель")}: {selectedRevision.parent_revision_id ?? ui("Original model", "Исходная модель")}</p>
      <p>{ui("Model artifact", "Артефакт модели")}: {selectedRevision.model_sha256}</p>
      <ul>{selectedRevision.rules.map(rule => {
        const previous = selectedParent?.rules.find(item => item.rule_id === rule.rule_id);
        return <li key={rule.rule_id}>{rule.feature} {rule.operator} {rule.threshold} → {rule.bound === "lower" ? "≥" : "≤"} {rule.value}
          {previous && JSON.stringify(previous) !== JSON.stringify(rule) && <span> ({ui("previous", "было")}: {previous.feature} {previous.operator} {previous.threshold} → {previous.bound === "lower" ? "≥" : "≤"} {previous.value})</span>}
        </li>;
      })}</ul>
      {selectedParent?.rules.filter(rule => !selectedRevision.rules.some(item => item.rule_id === rule.rule_id)).map(rule =>
        <p key={rule.rule_id}>{ui("Removed rule", "Удалено правило")}: {rule.feature} {rule.operator} {rule.threshold}</p>)}
    </details>}
    {!history && !error && <p role="status">{ui("Loading saved expert rules…", "Загрузка сохранённых экспертных правил…")}</p>}
    {error && <p role="alert">{error}</p>}
    {pollError && <p role="alert">{pollError}</p>}
    <SavedExpertJob session={session} run={runId}
      suggestedId={job?.job_id ?? sessionStorage.getItem(lastJobKey) ?? ""} />
    {job && <div>
      <ExpertJobProgress job={job} />
      {jobActive && <Button type="button" disabled={project.read_only || jobControlBusy} onClick={() => void controlJob("cancel")}>{ui("Request cancellation", "Запросить отмену")}</Button>}
      {job.status === "queued" && <Button type="button" disabled={project.read_only || jobControlBusy} onClick={() => void controlJob("resume")}>{ui("Resume saved job", "Продолжить сохранённую задачу")}</Button>}
    </div>}
    {selectedRevision?.fine_tuning_summary && <p>
      {ui("Epochs completed", "Выполнено эпох")}: {selectedRevision.fine_tuning_summary.epochs_ran} / {selectedRevision.fine_tuning_epochs}; {ui("best epoch", "лучшая эпоха")}: {selectedRevision.fine_tuning_summary.best_epoch}; VALIDATION loss: {selectedRevision.fine_tuning_summary.validation_loss}; {ui("learning rate", "скорость обучения")}: {selectedRevision.fine_tuning_summary.learning_rate}; {ui("batch size", "размер пакета")}: {selectedRevision.fine_tuning_summary.batch_size}; patience: {selectedRevision.fine_tuning_summary.patience ?? ui("disabled", "отключено")}
    </p>}
    {pending && !busy && <div role="status">
      <p>{ui("The response is uncertain. Recover the exact saved request before starting another operation.",
        "Ответ не получен. Восстановите тот же запрос перед новой операцией.")}</p>
      {pending.kind === "native_parameter_edit" && <p>{ui("Frozen scalar edits", "Правок в сохранённом запросе")} · {pending.native?.draft.edits.length}</p>}
      {pending.kind === "fine-tune" && <p>{ui("Saved training request", "Сохранённый запрос дообучения")}: {pending.revision === null ? ui("Original model", "Исходная модель") : pending.revision}; {ui("epochs", "эпохи")}: {pending.epochs}; {pending.config ? JSON.stringify(pending.config) : ui("original run settings (legacy request)", "настройки исходного запуска (старый запрос)")}</p>}
      <Button disabled={project.read_only || !history} type="button" onClick={() => void perform(pending)}>
        {ui("Recover exact request", "Восстановить тот же запрос")}
      </Button>
      <Button disabled={project.read_only} type="button" onClick={() => {
        sessionStorage.removeItem(storageKey); setPending(undefined); setError("");
      }}>{ui("Dismiss recovery (does not cancel work)", "Закрыть восстановление (не отменяет работу)")}</Button>
    </div>}
    <label>{ui("Model revision", "Версия модели")}
      <select disabled={!history} value={selected ?? "__missing__"}
        data-ruflex-action="expert_rules.select_revision"
        onChange={event => {
          const id = event.target.value;
          if (event.target.selectedIndex < 0) return;
          if (id === "") select();
          else {
            const revision = history?.revisions.find(item => item.revision_id === id);
            if (!revision) return;
            select(revision);
          }
          sessionStorage.removeItem(`ruflex.expert.open:${project.project_id}:${runId}`);
        }}>
        {selected === undefined && <option value="__missing__" disabled>{ui("Choose a model version", "Выберите версию модели")}</option>}
        <option value="">{ui("Original model", "Исходная модель")}</option>
        {history?.revisions.map(revision => <option key={revision.revision_id} value={revision.revision_id}>
          {revision.kind === "native_parameter_edit" ? ui("Parameter edit", "Правка параметров") : revision.schema_version === 2 ? ui("Fine-tuning without mandatory bounds", "Дообучение без обязательных границ") : revision.fine_tuning_epochs ? ui("Fine-tuned", "После дообучения") : ui("Expert rules", "Экспертные правила")} · {revision.kind === "native_parameter_edit" ? revision.revision_id.slice(0,8) : revision.revision_id}
        </option>)}
      </select>
    </label>
    {(run.model_kind === "deep_fuzzy_feature_learning" || run.model_spec?.membership_kind === "sigmoid") &&
      <p data-testid="native-continuation-scope">{ui(
      "Continue or edit saved weights in a separate version. Edits are verified overlays on the original checkpoint.",
      "Дообучение и ручная правка сохранённых весов в отдельной версии. Правки проверяются поверх исходного checkpoint.")}</p>}
    {revisionId !== undefined && (run.model_kind === "deep_fuzzy_feature_learning" ||
      (run.model_kind === "flat_neuro_fuzzy" && ["gaussian", "sigmoid"].includes(String(run.model_spec?.membership_kind ?? "gaussian")))) && <NativeParameterEditor session={session} runId={runId} revision={revisionId}
      modelSha={selected ? selectedRevision?.model_sha256 : run.model_artifact_sha256}
      preprocessingSha={run.preprocessing_artifact_sha256} readOnly={project.read_only} canSave={canWrite}
      onCommit={(draft, preview) => {
        if (!canWrite || actionLock.current || draft.binding.revision_id !== revisionId) return;
        void perform({id: crypto.randomUUID(), kind: "native_parameter_edit", revision: revisionId,
          generation: generation.current, native: {draft,preview}});
      }} />}
    <div>
      <p>{ui("Transport package: model bytes are opaque. No automatic import or fine-tuning without the original dataset.",
        "Пакет переноса: байты модели не исполняются при проверке. Автоматического импорта нет; дообучение требует исходного датасета.")}</p>
      <Button type="button" disabled={!selectedRevision} data-ruflex-action="expert_rules.package_export" onClick={() => {
        if (!selectedRevision) return;
        const target = selectedRevision.revision_id;
        const token = generation.current;
        void studioApi.downloadExpertPackage(session, runId, target).then(blob => {
          if (mounted.current && generation.current === token) downloadExpertBlob(blob, `expert-version-${target}.zip`);
        }).catch(e => {if (mounted.current && generation.current === token) setError(String(e));});
      }}>{ui("Download version package", "Скачать пакет версии")}</Button>
      <label>{ui("Verify version package", "Проверить пакет версии")} <input type="file" accept=".zip,application/zip" data-ruflex-action="expert_rules.package_verify" onChange={event => {
        const file = event.target.files?.[0];
        if (!file) return;
        if (file.size > 20 * 1024 * 1024) { setError(ui("ZIP exceeds 20 MiB.", "ZIP превышает 20 МиБ.")); return; }
        const reader = new FileReader();
        reader.onload = () => {
          if (!mounted.current) return;
          const encoded = String(reader.result).split(",")[1];
          void studioApi.verifyExpertPackage(session, encoded).then(result => {
            if (mounted.current) setPackageReport(`${ui("Package verified", "Пакет проверен")}: ${result.sha256}`);
          }).catch(e => {if (mounted.current) setError(String(e));});
        };
        reader.onerror = () => {if (mounted.current) setError(ui("Cannot read ZIP.", "Не удалось прочитать ZIP."));};
        reader.readAsDataURL(file);
      }} /></label>
      {packageReport && <p role="status">{packageReport}</p>}
    </div>
    <form onSubmit={save}>
      <fieldset disabled={!canEdit}>
        {draft.map((rule, index) => <fieldset key={index}>
          <legend>{ui("Rule", "Правило")} {index + 1}</legend>
          <label>{ui("Feature", "Признак")} <select value={rule.feature} onChange={event => updateRule(index, { feature: event.target.value })}>
            {run.feature_columns.map(feature => <option key={feature}>{feature}</option>)}
          </select></label>
          <label>{ui("Operator", "Оператор")} <select value={rule.operator} onChange={event => updateRule(index, { operator: event.target.value as RuleDraft["operator"] })}>
            {[">", ">=", "<", "<="].map(operator => <option key={operator}>{operator}</option>)}
          </select></label>
          <label>{ui("Threshold", "Порог")} <input required type="number" step="any" value={rule.threshold}
            onChange={event => updateRule(index, { threshold: event.target.value })} /></label>
          <label>{ui("Bound type", "Тип границы")} <select value={rule.bound} onChange={event => updateRule(index, { bound: event.target.value as RuleDraft["bound"] })}>
            <option value="lower">{ui("Lower", "Нижняя")}</option><option value="upper">{ui("Upper", "Верхняя")}</option>
          </select></label>
          <label>{ui("Bound value", "Значение границы")} <input required type="number" step="any" value={rule.value}
            onChange={event => updateRule(index, { value: event.target.value })} /></label>
          <Button type="button" view="outlined" onClick={() => { generation.current += 1; setDraft(current => current.filter((_, position) => position !== index)); }}>
            {ui("Remove rule from draft", "Удалить правило из черновика")}
          </Button>
        </fieldset>)}
        <Button type="button" view="outlined" disabled={draft.length >= 100}
          onClick={() => { generation.current += 1; setDraft(current => [...current, { feature: run.feature_columns[0], operator: ">", threshold: "", bound: "lower", value: "" }]); }}>
          {ui("Add mandatory rule", "Добавить обязательное правило")}
        </Button>
        <Button type="submit" disabled={!canWrite || !draft.length} data-ruflex-action="expert_rules.save">
          {ui("Save mandatory rules", "Сохранить обязательные правила")}
        </Button>
      </fieldset>
    </form>
    <form onSubmit={event => {
      event.preventDefault();
      if (!pending && canWrite && revisionId !== undefined) void perform({id: crypto.randomUUID(), kind: "csv", csv: csvText,
        revision: revisionId, generation: generation.current});
    }}>
      <fieldset disabled={!canWrite}>
        <legend>{ui("Batch CSV forecast", "Пакетный прогноз CSV")}</legend>
        <p>{ui("Up to 2 MiB and 10000 rows. Exact model features only; this does not replace the training dataset.",
          "До 2 МиБ и 10000 строк. Только точные имена признаков модели. Обучающий датасет не изменяется.")}</p>
        <label>{ui("CSV file", "Файл CSV")} <input type="file" accept=".csv,text/csv" onChange={event => {
          void readCSV(event.target.files?.[0]);
        }} /></label>
        {fileReading && <p role="status">{ui("Reading CSV…", "Чтение CSV…")}</p>}
        <label>{ui("CSV inputs", "Входы CSV")} <textarea required value={csvText} onChange={event => {
          csvGeneration.current += 1; csvReading.current = false; setFileReading(false); setCSVText(event.target.value);
        }} /></label>
        <Button type="submit" data-ruflex-action="expert_rules.batch">{ui("Calculate CSV forecast", "Рассчитать прогноз CSV")}</Button>
        <Button type="button" disabled={!selected} data-ruflex-action="expert_rules.validation" onClick={() => {
          if (!pending && canWrite && selectedRevision) void perform({id: crypto.randomUUID(), kind: "validation",
            revision: selectedRevision.revision_id, generation: generation.current});
        }}>{ui("Compare on original VALIDATION", "Сравнить на исходном VALIDATION")}</Button>
      </fieldset>
    </form>
    <label>{ui("Saved batch", "Сохранённый пакет")}
      <select value={batchId} onChange={event => setBatchId(event.target.value)}>
        <option value="">{ui("Select a saved result", "Выберите сохранённый результат")}</option>
        {batches.map(batch => <option key={batch.batch_id} value={batch.batch_id}>{batch.kind} · {batch.batch_id}</option>)}
      </select>
    </label>
    {shownBatch && <ExpertBatchResult batch={shownBatch} session={session} runId={runId} onError={setError} />}
    <form data-testid="expert-fine-tune-settings" onSubmit={event => {
      event.preventDefault();
      if (canWrite && revisionId !== undefined && fineTuneRequest && !pending) void perform({id: crypto.randomUUID(), kind: "fine-tune",
        revision: revisionId, ...fineTuneRequest, generation: generation.current}, true);
    }}>
      <fieldset disabled={!canEdit}>
        <legend>{ui("Fine-tuning settings", "Настройки дообучения")}</legend>
        <p>{inheritedFineTune.source
          ? `${ui("Inherited from saved training stage", "Унаследовано из этапа дообучения")}: ${inheritedFineTune.source}`
          : ui("Defaults: original run settings; one epoch.", "По умолчанию: настройки исходного запуска; одна эпоха.")}
          {Object.keys(fineTuneOverrides).length > 0 && ` · ${ui("Explicit edits", "Явно изменённые настройки")}`}</p>
        <label>{ui("Maximum epochs", "Максимум эпох")} <input required type="number" min="1" max="100" step="1" value={fineTuneDraft.epochs}
          data-ruflex-action="expert_rules.fine_tune_epochs" onChange={event => updateFineTune("epochs", event.target.value)} /></label>
        <label>{ui("Learning rate", "Скорость обучения")} <input required type="number" min="0" max="1" step="any" value={fineTuneDraft.learning_rate}
          data-ruflex-action="expert_rules.fine_tune_learning_rate" onChange={event => updateFineTune("learning_rate", event.target.value)} /></label>
        <label>{ui("Batch size", "Размер пакета")} <input required type="number" min="1" max="100000" step="1" value={fineTuneDraft.batch_size}
          data-ruflex-action="expert_rules.fine_tune_batch_size" onChange={event => updateFineTune("batch_size", event.target.value)} /></label>
        <label>{ui("Early stopping patience (empty = disabled)", "Терпение ранней остановки (пусто — отключено)")} <input type="number" min="1" max="2000" step="1" value={fineTuneDraft.patience}
          data-ruflex-action="expert_rules.fine_tune_patience" onChange={event => updateFineTune("patience", event.target.value)} /></label>
        {!fineTuneRequest && <p role="status">{ui("Check training settings: epochs 1–100, learning rate > 0 and ≤ 1, batch 1–100000, patience 1–2000 or empty.", "Проверьте настройки: эпохи 1–100, скорость > 0 и ≤ 1, пакет 1–100000, терпение 1–2000 или пусто.")}</p>}
        <Button type="button" data-ruflex-action="expert_rules.fine_tune_reset" disabled={!Object.keys(fineTuneOverrides).length} onClick={() => {
          generation.current += 1; setFineTuneOverrides({});
        }}>{ui("Restore inherited settings", "Вернуть унаследованные настройки")}</Button>
        <Button type="submit" disabled={!canWrite || !fineTuneRequest} data-ruflex-action="expert_rules.fine_tune">{ui("Continue training", "Продолжить обучение")}</Button>
      </fieldset>
    </form>
    <form onSubmit={predict}>
      <fieldset disabled={project.read_only ? !selectionReady || busy : !canWrite}>
        <legend>{ui("Raw input values", "Исходные значения признаков")}</legend>
        {run.feature_columns.map(feature => <label key={feature}>{feature} <input required type="number" step="any"
          value={inputs[feature] ?? ""} onChange={event => {
            inferenceGeneration.current += 1; setInference(undefined);
            setInputs({ ...inputs, [feature]: event.target.value });
          }} /></label>)}
        {project.read_only ? <Button type="submit" data-ruflex-action="expert_rules.inference">{ui("Calculate without saving", "Рассчитать без сохранения")}</Button>
          : <Button type="submit" data-ruflex-action="expert_rules.predict">{ui("Calculate and save forecast", "Рассчитать и сохранить прогноз")}</Button>}
      </fieldset>
    </form>
    {inference && <div role="status" data-testid="expert-inference-result">
      <p>{ui("Unsaved forecast (read-only)", "Прогноз без сохранения (только чтение)")}</p>
      <p>{ui("Version", "Версия")}: {inference.revision_id ?? ui("Original model", "Исходная модель")}</p>
      <p>{ui("Model artifact", "Артефакт модели")}: {inference.model_sha256}</p>
      <p>{ui("Base prediction", "Исходный прогноз")}: {inference.base_prediction}; {ui("Final prediction", "Итоговый прогноз")}: {inference.final_prediction}</p>
      <p>{ui("Matched rules", "Сработавшие правила")}: {inference.matched_rule_ids.join(", ") || "—"}</p>
    </div>}
    {Boolean(history?.predictions.length) && <table>
      <thead><tr>
        <th>{ui("Revision", "Версия")}</th><th>{ui("Inputs", "Входы")}</th><th>{ui("Base prediction", "Исходный прогноз")}</th>
        <th>{ui("Final prediction", "Итоговый прогноз")}</th><th>{ui("Matched rules", "Сработавшие правила")}</th>
      </tr></thead>
      <tbody>{history?.predictions.map(result => <tr key={result.prediction_id}>
        <td>{result.revision_id ?? ui("Original model", "Исходная модель")}</td>
        <td>{Object.entries(result.inputs).map(([feature, value]) => `${feature} = ${value}`).join(", ")}</td>
        <td>{result.base_prediction}</td><td>{result.final_prediction}</td>
        <td>{result.matched_rule_ids.map(id => {
          const rule = history.revisions.find(revision => revision.revision_id === result.revision_id)?.rules.find(item => item.rule_id === id);
          if (!rule) return id;
          const bound = rule.bound === "lower" ? "≥" : "≤";
          return `${rule.feature} ${rule.operator} ${rule.threshold} → ${bound} ${rule.value}`;
        }).join(", ") || "—"}</td>
      </tr>)}</tbody>
    </table>}
  </section>;
}
