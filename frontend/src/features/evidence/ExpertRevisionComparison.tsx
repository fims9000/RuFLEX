import { useEffect, useState } from "react";
import { ComparedExpertRevision, ExpertRevision, ExpertRevisionComparison as Comparison, ExpertRule, ProductApiError, studioApi } from "../../api";
import { Button } from "../../components/StudioPrimitives";
import { ui } from "../../design/language";
import { formatNativeParameter } from "./nativeRulesSnapshot";

type Context = {session: string; runId: string; preprocessingSha: string | null | undefined; revisions: ExpertRevision[]};
type Pair = Omit<Context, "revisions"> & {baseline: ExpertRevision; candidate: ExpertRevision};
const isSha = (value: string) => /^[0-9a-f]{64}$/.test(value);

function matches(result: Comparison, {runId, preprocessingSha, baseline, candidate}: Pair) {
  const bound = (value: ComparedExpertRevision, selected: ExpertRevision) => value
    && value.revision_id === selected.revision_id && value.model_sha256 === selected.model_sha256
    && isSha(value.model_sha256) && value.preprocessing_sha256 === preprocessingSha
    && isSha(value.preprocessing_sha256) && isSha(value.rules_sha256) && isSha(value.structure_sha256)
    && isSha(value.mandatory_bounds_sha256);
  return !!result && result.schema_version === 1 && result.source_run_id === runId
    && bound(result.baseline, baseline) && bound(result.candidate, candidate)
    && result.baseline.structure_sha256 === result.candidate.structure_sha256
    && Array.isArray(result.native_changes) && Array.isArray(result.mandatory_bounds?.added)
    && Array.isArray(result.mandatory_bounds?.removed) && Array.isArray(result.mandatory_bounds?.modified);
}

export function ExpertRevisionComparison(props: Context) {
  return <Selection key={JSON.stringify([props.session, props.runId, props.preprocessingSha])} {...props} />;
}

function Selection({revisions, ...context}: Context) {
  const [baselineId, setBaseline] = useState("");
  const [candidateId, setCandidate] = useState("");
  const baseline = revisions.find(item => item.revision_id === baselineId);
  const candidate = revisions.find(item => item.revision_id === candidateId);
  const options = () => <>
    <option value="">{ui("Choose a saved version", "Выберите сохранённую версию")}</option>
    {revisions.map(item => <option key={item.revision_id} value={item.revision_id}>
      {item.kind === "native_parameter_edit" ? ui("Parameter edit", "Правка параметров") : item.schema_version === 2 ? ui("Fine-tuning without mandatory bounds", "Дообучение без обязательных границ") : item.fine_tuning_epochs ? ui("Fine-tuned", "После дообучения") : ui("Expert rules", "Экспертные правила")} · {item.revision_id}
    </option>)}
  </>;
  return <details data-testid="expert-revision-comparison">
    <summary>{ui("Compare two saved expert versions", "Сравнить две сохранённые экспертные версии")}</summary>
    <p>{ui("Select both versions explicitly. This is a read-only history comparison, independent of the forecast version.",
      "Явно выберите обе версии. Это сравнение истории без записи, независимо от версии для прогноза.")}</p>
    <label>{ui("Baseline version", "Базовая версия")}
      <select data-ruflex-action="expert_rules.compare_baseline" value={baseline?.revision_id ?? ""}
        onChange={event => setBaseline(event.target.value)}>{options()}</select></label>
    <label>{ui("Candidate version", "Сравниваемая версия")}
      <select data-ruflex-action="expert_rules.compare_candidate" value={candidate?.revision_id ?? ""}
        onChange={event => setCandidate(event.target.value)}>{options()}</select></label>
    {baseline && candidate ? <PairComparison key={JSON.stringify([baseline, candidate])}
      {...context} baseline={baseline} candidate={candidate} /> :
      <p>{ui("Choose both saved versions to compare.", "Для сравнения выберите обе сохранённые версии.")}</p>}
  </details>;
}

function PairComparison(pair: Pair) {
  const {session, runId, baseline, candidate} = pair;
  const [request, setRequest] = useState(0);
  const [result, setResult] = useState<Comparison>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    if (!request) return;
    let active = true;
    studioApi.compareExpertRevisions(session, runId, baseline.revision_id, candidate.revision_id).then(value => {
      if (!active) return;
      if (!matches(value, pair)) throw new Error(ui("Comparison binding mismatch.", "Сравнение не соответствует выбранным версиям."));
      setResult(value);
    }).catch(failure => {
      if (active) {
        const message = failure instanceof ProductApiError && failure.status === 404
          ? ui("A selected version or source run is unavailable.", "Выбранная версия или исходный запуск недоступны.")
          : failure instanceof ProductApiError && failure.status === 422
            ? ui("The versions are incompatible or their saved artifacts failed verification.", "Версии несовместимы или их сохранённые артефакты не прошли проверку.")
            : ui("Could not compare the selected versions.", "Не удалось сравнить выбранные версии.");
        setError(`${message} ${String(failure)}`);
      }
    }).finally(() => {if (active) setLoading(false);});
    return () => {active = false;};
    // Each mounted instance is bound to the complete pair and project by its key.
  }, [request, session, runId, baseline.revision_id, candidate.revision_id]);
  return <>
    <Button type="button" data-ruflex-action="expert_rules.compare_versions" disabled={loading} onClick={() => {
      setResult(undefined); setError(""); setLoading(true); setRequest(value => value + 1);
    }}>{ui("Compare selected versions", "Сравнить выбранные версии")}</Button>
    {loading && <p role="status">{ui("Comparing versions…", "Сравнение версий…")}</p>}
    {error && <p role="alert">{error}</p>}
    {result && <ComparisonResult result={result} />}
  </>;
}

function Bound({rule}: {rule: ExpertRule}) {
  return <span>{rule.feature} {rule.operator} {formatNativeParameter(rule.threshold)} → y {rule.bound === "lower" ? "≥" : "≤"} {formatNativeParameter(rule.value)}</span>;
}

function ComparisonResult({result}: {result: Comparison}) {
  const {mandatory_bounds: bounds, native_changes: changes} = result;
  return <section data-testid="expert-revision-comparison-result">
    <p>{ui("Source run", "Исходный запуск")}: {result.source_run_id}</p>
    <dl>{([['Baseline', 'Базовая версия', result.baseline], ['Candidate', 'Сравниваемая версия', result.candidate]] as const).map(([en, ru, version]) =>
      <div key={en}><dt>{ui(en, ru)}: {version.revision_id}</dt>
        <dd>{ui("Model SHA-256", "SHA-256 модели")}: {version.model_sha256}</dd>
        <dd>{ui("Preprocessing SHA-256", "SHA-256 предобработки")}: {version.preprocessing_sha256}</dd>
        <dd>{ui("Native rules SHA-256", "SHA-256 обученных правил")}: {version.rules_sha256}</dd>
        <dd>{ui("Structure SHA-256", "SHA-256 структуры")}: {version.structure_sha256}</dd>
        <dd>{ui("Mandatory bounds SHA-256", "SHA-256 обязательных границ")}: {version.mandatory_bounds_sha256}</dd>
      </div>)}</dl>
    <h4>{ui("Mandatory forecast bounds", "Обязательные границы прогноза")}</h4>
    <p>{ui("Added", "Добавлено")}: {bounds.added.length}; {ui("Removed", "Удалено")}: {bounds.removed.length}; {ui("Modified", "Изменено")}: {bounds.modified.length}</p>
    {!bounds.added.length && !bounds.removed.length && !bounds.modified.length && <p>{ui("No mandatory bound changes.", "Обязательные границы не изменились.")}</p>}
    <dl>{bounds.added.map(rule => <div key={rule.rule_id}><dt>{ui("Added", "Добавлено")}: {rule.rule_id}</dt><dd><Bound rule={rule} /></dd></div>)}
      {bounds.removed.map(rule => <div key={rule.rule_id}><dt>{ui("Removed", "Удалено")}: {rule.rule_id}</dt><dd><Bound rule={rule} /></dd></div>)}
      {bounds.modified.map(change => <div key={change.rule_id}><dt>{ui("Modified", "Изменено")}: {change.rule_id}</dt>
        <dd>{ui("Before", "До")}: <Bound rule={change.before} /></dd><dd>{ui("After", "После")}: <Bound rule={change.after} /></dd></div>)}</dl>
    <h4>{ui("Native parameter changes", "Изменения обученных параметров")}: {changes.length}</h4>
    {!changes.length && <p>{ui("No stored native parameter changes.", "Сохранённые обученные параметры не изменились.")}</p>}
    <dl>{changes.map(change => <div key={change.address}><dt>{change.address} ({change.metadata.dtype}, [{change.metadata.shape.join(", ")}])</dt>
      <dd>{ui("Before", "До")}: {formatNativeParameter(change.before)}</dd>
      <dd>{ui("After", "После")}: {formatNativeParameter(change.after)}</dd></div>)}</dl>
    <p>{ui("Exact stored values only. Differences do not establish improved quality or behavior.",
      "Только точные сохранённые значения. Различия не доказывают улучшения качества или поведения модели.")}</p>
  </section>;
}
