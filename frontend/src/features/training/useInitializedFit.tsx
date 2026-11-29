import {useEffect, useRef, useState} from "react";
import {InitFitRequest, ProductJob, TrainingRun, studioApi} from "../../api";
import {ui} from "../../design/language";

const noRequests: InitFitRequest[] = [];
const terminal = (job?: ProductJob) => !!job && ["succeeded", "failed", "cancelled"].includes(job.status);

function savedRequests(key: string, legacyPrefix: string): InitFitRequest[] {
  const stored = localStorage.getItem(key);
  if (stored) {
    const queue = JSON.parse(stored) as InitFitRequest[];
    if (!Array.isArray(queue) || queue.some(item => !item?.request_id || !item.initialization_artifact_sha256))
      throw new Error("Invalid saved initialization requests.");
    return queue;
  }
  const requests = new Map<string, InitFitRequest>();
  // S03 stored one payload per form. Recover all of those before accepting a new fit.
  for (const name of Object.keys(localStorage)) {
    if (!name.startsWith(legacyPrefix) || !name.endsWith(":pending")) continue;
    const payload = localStorage.getItem(name);
    if (!payload) continue;
    const request = JSON.parse(payload) as InitFitRequest;
    if (!request?.request_id || !request.initialization_artifact_sha256)
      throw new Error("Invalid saved initialization request.");
    requests.set(request.request_id, request);
  }
  return [...requests.values()];
}

export function useInitializedFit(session: string, projectId: string, readOnly: boolean,
  onRun: (run: TrainingRun) => void) {
  const key = `ruflex:init-fit:${projectId}`;
  const [storedQueue, setQueue] = useState<InitFitRequest[] | null>(() => {
    try { return savedRequests(key, `ruflex:init:${projectId}:`); }
    catch { return null; }
  });
  const queue = storedQueue ?? noRequests;
  const request = queue[0];
  const [job, setJob] = useState<ProductJob>();
  const [runRecovered, setRunRecovered] = useState(false);
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const mounted = useRef(false), locked = useRef(false), currentRun = useRef(onRun);
  currentRun.current = onRun;
  const active = storedQueue === null || (!!request && (!terminal(job) || queue.length > 1));

  function accept(result: ProductJob, expectedId: string) {
    if (result.job_id !== expectedId) throw new Error("Unexpected initialization job ID.");
    setJob(previous => previous?.job_id === result.job_id && terminal(previous) ? previous : result);
  }

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    if (!request) return;
    let live = true, timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const result = await studioApi.initializedJob(session, request.request_id);
        if (!live) return;
        accept(result, request.request_id);
        setError("");
        if (terminal(result) && queue.length > 1) {
          const remaining = queue.slice(1);
          localStorage.setItem(key, JSON.stringify(remaining));
          setJob(undefined);
          setQueue(remaining);
          return;
        }
        if (result.status === "succeeded") {
          const run = await studioApi.getTrainingRun(session, result.output.run_id);
          if (!live) return;
          if (run.initialization_artifact_sha256 !== request.initialization_artifact_sha256)
            throw new Error(ui("The saved training result does not match.", "Артефакт успешного обучения не совпадает с запросом."));
          currentRun.current(run);
          setRunRecovered(true);
        } else if (!terminal(result)) {
          timer = setTimeout(poll, 500);
        }
      } catch (reason) {
        if (!live) return;
        setError(String(reason));
        timer = setTimeout(poll, 1000);
      }
    }
    void poll();
    return () => { live = false; clearTimeout(timer); };
  }, [key, queue, request, session, refresh]);

  async function operation(expectedId: string, action: () => Promise<ProductJob>) {
    if (locked.current || readOnly) return;
    locked.current = true;
    setBusy(true);
    setError("");
    try {
      const result = await action();
      if (mounted.current) {
        accept(result, expectedId);
        setRefresh(value => value + 1);
      }
    } catch (reason) {
      if (mounted.current) setError(String(reason));
    } finally {
      locked.current = false;
      if (mounted.current) setBusy(false);
    }
  }

  function start(payload: InitFitRequest) {
    if (active || readOnly || locked.current) return;
    void operation(payload.request_id, async () => {
      localStorage.setItem(key, JSON.stringify([payload]));
      setJob(undefined);
      setRunRecovered(false);
      setQueue([payload]);
      return studioApi.startInitializedFit(session, payload);
    });
  }

  return {
    active,
    start,
    isBlocked: () => locked.current || active,
    monitor: storedQueue === null ? <p role="alert">{ui(
      "The saved initialization request could not be read. A new fit is blocked.",
      "Не удалось прочитать сохранённый запрос. Новый запуск заблокирован.",
    )}</p> : request && <div className="info-message" data-testid="initialization-recovery">
      {active && <>
        <p role="status">{ui("A request with saved initial parameters awaits confirmation.",
          "Ожидаем подтверждения запуска с сохранёнными начальными параметрами.")}</p>
        <button type="button" data-ruflex-action="init.retry" disabled={busy || readOnly}
          onClick={() => void operation(request.request_id, () => studioApi.startInitializedFit(session, request))}>
          {ui("Recover request", "Восстановить тот же запрос")}</button>
        <button type="button" data-ruflex-action="init.cancel" disabled={busy || readOnly}
          onClick={() => void operation(request.request_id, () => studioApi.cancelInitializedFit(session, request.request_id))}>
          {ui("Cancel training", "Отменить обучение")}</button>
      </>}
      {job && <p role="status" data-testid="initialization-job">{{
        queued: ui("Queued", "В очереди"), running: ui("Training", "Идёт обучение"),
        succeeded: runRecovered ? ui("Training complete", "Обучение завершено") : ui("Reading saved result", "Открываем результат"),
        failed: ui("Training failed", "Ошибка обучения"), cancelled: ui("Training cancelled", "Обучение отменено"),
      }[job.status]} {job.error}</p>}
      {error && <p role="alert">{error}</p>}
    </div>,
  };
}
