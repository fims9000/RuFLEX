import { useEffect, useState } from "react";
import { NativeRules, studioApi } from "../../api";
import { ui } from "../../design/language";
import { Button } from "../../components/StudioPrimitives";
import { downloadExpertBlob } from "./ExpertBatchResult";
import { nativeRulesDownload, nativeRulesMatch, formatNativeParameter } from "./nativeRulesSnapshot";

type Selection = {session: string; runId: string; revision: string | null;
  modelSha: string | undefined; preprocessingSha: string | null | undefined;
  parentRevision: string | null | undefined; parentModelSha: string | undefined};

export function NativeTrainedRules(props: Selection) {
  // Reset state in the selection render itself, before passive effect cleanup.
  return <NativeRulesSelection key={JSON.stringify([props.session, props.runId, props.revision,
    props.modelSha, props.preprocessingSha, props.parentRevision, props.parentModelSha])} {...props} />;
}

function NativeRulesSelection({session, runId, revision, modelSha, preprocessingSha, parentRevision, parentModelSha}: Selection) {
  const [snapshot, setSnapshot] = useState<{rules: NativeRules; json: string}>();
  const rules = snapshot?.rules;
  const [downloadError, setDownloadError] = useState("");
  const [error, setError] = useState("");
  const [comparison, setComparison] = useState<Awaited<ReturnType<typeof studioApi.nativeExpertChanges>>>();
  const [comparisonError, setComparisonError] = useState("");
  useEffect(() => {
    let active = true;
    setComparison(undefined); setComparisonError("");
    if (revision) studioApi.nativeExpertChanges(session, runId, revision).then(result => {
      if (!active) return;
      if (result.source_run_id !== runId || result.revision_id !== revision || result.model_sha256 !== modelSha
          || result.parent_revision_id !== parentRevision || result.parent_model_sha256 !== parentModelSha) {
        setComparisonError(ui("Comparison does not match the selected version.", "Сравнение не соответствует выбранной версии."));
        return;
      }
      setComparison(result);
    }).catch(e => {if (active) setComparisonError(String(e));});
    return () => {active = false;};
  }, [session, runId, revision, modelSha, parentRevision, parentModelSha]);
  useEffect(() => {
    let active = true;
    setSnapshot(undefined); setError("");
    studioApi.nativeExpertRulesSnapshot(session, runId, revision).then(result => {
      if (!active) return;
      if (!nativeRulesMatch(result.rules, {runId, revision, modelSha, preprocessingSha})) {
        setError(ui("Rule inspection does not match the selected version.", "Правила не соответствуют выбранной версии."));
        return;
      }
      setSnapshot(result);
    }).catch(e => {if (active) setError(String(e));});
    return () => {active = false;};
  }, [session, runId, revision, modelSha, preprocessingSha]);
  return <details data-testid="native-trained-rules">
    <summary>{ui("Rules of the trained model (read-only)", "Правила обученной модели (просмотр)")}</summary>
    <p>{ui("These are the model's native rules, separate from mandatory forecast bounds.",
      "Это настоящие правила модели, отдельные от обязательных границ прогноза.")}</p>
    <p>{ui("Input-layer conditions use normalized features; the decision layer can use hidden concepts. Gate probability is not the contribution to a particular prediction.",
      "Входной слой использует нормализованные признаки, решающий — в том числе скрытые понятия. Вероятность включения правила не равна его вкладу в конкретный прогноз.")}</p>
    {!rules && !error && <p role="status">{ui("Loading model rules…", "Загрузка правил модели…")}</p>}
    {error && <p role="alert">{error}</p>}
    {comparisonError && <p role="alert">{comparisonError}</p>}
    {downloadError && <p role="alert">{downloadError}</p>}
    {comparison && <details data-testid="native-parameter-changes">
      <summary>{ui("Parameter changes from parent", "Изменения параметров относительно родителя")}: {comparison.changes.length}</summary>
      <p>{ui("Parent model", "Модель родителя")}: {comparison.parent_model_sha256}</p>
      <p>{ui("Exact stored values. Differences do not establish an improvement in quality.", "Точные сохранённые значения. Различия сами по себе не означают улучшения качества.")}</p>
      {comparison.changes.length === 0 && <p>{ui("No stored parameter changes from the parent.", "Сохранённые параметры модели не изменились относительно родителя.")}</p>}
      <dl>{comparison.changes.map(change => <div key={change.address}><dt>{change.address}</dt>
        <dd>{ui("Before", "До")}: {formatNativeParameter(change.before)}</dd>
        <dd>{ui("After", "После")}: {formatNativeParameter(change.after)}</dd></div>)}</dl>
    </details>}
    {rules && snapshot && <>
      <p>{ui("Selected version", "Выбранная версия")}: {rules.revision_id ?? ui("Original model", "Исходная модель")}</p>
      <p>{ui("Preprocessing artifact", "Артефакт предобработки")}: {rules.preprocessing_sha256}</p>
      <Button type="button" data-ruflex-action="expert_rules.native_rules_export" onClick={() => {
        setDownloadError("");
        try {
          const {blob, filename} = nativeRulesDownload(snapshot.json, {runId, revision, modelSha, preprocessingSha});
          downloadExpertBlob(blob, filename);
        } catch (failure) {
          setDownloadError(ui("Could not download model rules: ", "Не удалось скачать правила модели: ") + String(failure));
        }
      }}>{ui("Download trained rules JSON", "Скачать правила обученной модели (JSON)")}</Button>
      <p>{ui("Model artifact", "Артефакт модели")}: {rules.model_sha256}</p>
      <p>{ui("Rule parameters SHA-256", "SHA-256 параметров правил")}: {rules.rules_sha256}</p>
      {rules.layers.map(layer => <section key={layer.address}>
        <h4>{ui("Layer", "Слой")}: {layer.block_name}</h4>
        {layer.rules.map(rule => <details key={rule.rule_id}>
          <summary>{rule.rule_name}: {rule.antecedent}</summary>
          <p>{ui("Consequent", "Следствие")}: {rule.consequent}</p>
          <p>{ui("Gate probability", "Вероятность включения")}: {rule.gate_probability}</p>
          <p>{ui("Bound rule identity", "Идентичность правила в этой версии")}: {rule.rule_id}</p>
          <dl>{Object.entries(rule.parameters).map(([name, value]) => <div key={name}>
            <dt>{name} ({rule.parameter_metadata[name]?.dtype}, [{rule.parameter_metadata[name]?.shape.join(", ")}])</dt><dd>{formatNativeParameter(value)}</dd>
          </div>)}</dl>
        </details>)}
        <details><summary>{ui("Membership function parameters", "Параметры функций принадлежности")}</summary>
          {layer.variables.map(variable => <div key={variable.name}><strong>{variable.name}</strong>
            <p>{variable.membership_kind}; {ui("Terms", "Термы")}: {variable.terms.join(", ")}</p>
            <p>{ui("Effective parameters (after internal transforms)", "Действующие параметры (после внутренних преобразований)")}: {formatNativeParameter(variable.effective_parameters)}</p>
            <dl>{Object.entries(variable.parameters).map(([name, value]) => <div key={name}><dt>{name} ({variable.parameter_metadata?.[name]?.dtype}, [{variable.parameter_metadata?.[name]?.shape.join(", ")}])</dt><dd>{formatNativeParameter(value)}</dd></div>)}</dl>
          </div>)}
        </details>
      </section>)}
    </>}
  </details>;
}
