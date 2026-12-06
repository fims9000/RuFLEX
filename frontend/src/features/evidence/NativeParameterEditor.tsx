import {useEffect, useRef, useState} from "react";
import {ExpertRevision, NativeDraft, ProductApiError, NativeBinding, NativeEdit, NativeParameterSpec, NativePreview, NativeScalar, studioApi} from "../../api";
import {ui} from "../../design/language";

type Selection = {session: string; runId: string; revision: string | null; modelSha?: string;
  preprocessingSha?: string | null; readOnly: boolean; canSave?: boolean;
  onCommit?: (draft: NativeDraft, preview: NativePreview) => void};
type Suggestion = {tensor_key: string; index: number[]; value: string; nearest: NativeScalar};
const digest = (v: string) => /^[0-9a-f]{64}$/.test(v);
const sameIndex = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
const address = (edit: NativeEdit) => `${edit.tensor_key}[${edit.index.join(", ")}]`;
const decimalText = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
// Compare wire decimals exactly, including the sign of zero. Never round a user's string through Number.
function decimalIdentity(text: string): string {
  const [mantissa, power = "0"] = text.toLowerCase().split("e");
  const sign = mantissa.startsWith("-") ? "-" : "";
  const [whole, fraction = ""] = mantissa.replace(/^[+-]/, "").split(".");
  const digits = (whole + fraction).replace(/^0+/, "");
  if (!digits) return sign + "0";
  const significant = digits.replace(/0+$/, "");
  const exponent = BigInt(power) + BigInt(digits.length - significant.length - fraction.length);
  return sign + significant + "e" + exponent;
}
function validScalar(s: NativeScalar) {
  if (!s || typeof s.decimal !== "string" || s.decimal.length > 192 || !decimalText.test(s.decimal) ||
      !/^[0-9a-f]{8}$/.test(s.bits)) return false;
  const word = parseInt(s.bits, 16);
  const exponent = (word >>> 23) & 0xff;
  if (exponent === 0xff) return false;
  const significand = BigInt((word & 0x7fffff) + (exponent ? 0x800000 : 0));
  // binary32 equals sign × significand × 2^shift. For negative shifts, 2^-n = 5^n × 10^-n.
  const shift = (exponent || 1) - 150;
  const integer = significand * (shift < 0 ? 5n ** BigInt(-shift) : 2n ** BigInt(shift));
  const exact = (word >>> 31 ? "-" : "") + integer + "e" + Math.min(0, shift);
  return decimalIdentity(s.decimal) === decimalIdentity(exact);
}
function sameBinding(a: NativeBinding, b: NativeBinding) {
  return a && a.source_run_id === b.source_run_id && a.revision_id === b.revision_id &&
    a.parent_model_sha256 === b.parent_model_sha256 && a.structure_sha256 === b.structure_sha256 &&
    a.preprocessing_sha256 === b.preprocessing_sha256 && a.bounds_sha256 === b.bounds_sha256;
}
const axisNames: Record<string, string> = {
  rule: ui("rule", "правило"), term: ui("term", "терм"), concept: ui("concept", "скрытое понятие"),
  output: ui("output", "выход"), input: ui("decision input", "вход решающего слоя"),
};
const parameterMeanings: Record<string, string> = {
  centers: ui("Membership term center", "Центр терма"),
  slopes: ui("Signed sigmoid slope", "Наклон сигмоиды со знаком"),
  raw_spreads: ui("Gaussian term spread", "Ширина гауссова терма"),
  rule_logits: ui("Rule gate logit", "Логит включения правила"),
  raw_consequents: ui("Hidden rule consequent", "Заключение правила для скрытого понятия"),
  rule_weights: ui("Linear consequent coefficient", "Коэффициент линейного заключения правила"),
  rule_bias: ui("Linear consequent intercept", "Свободный член линейного заключения правила"),
};
export function nativeParameterLabel(key: string) {
  return parameterMeanings[key.split(".").at(-1)!] ?? key;
}
const transforms = {
  identity: ui("Stored value", "Хранимое значение"),
  sigmoid: ui("Sigmoid of the stored value", "Сигмоида хранимого значения"),
  softplus_min_spread: ui("Softplus plus the fixed minimum spread", "Softplus плюс фиксированная минимальная ширина"),
};
function validSpec(s: NativeParameterSpec, p: Selection) {
  const b = s.binding;
  return s.schema_version === 1 && b && b.source_run_id === p.runId && b.revision_id === p.revision &&
    b.parent_model_sha256 === p.modelSha && b.preprocessing_sha256 === p.preprocessingSha &&
    digest(b.structure_sha256) && digest(b.bounds_sha256) && Array.isArray(s.bounds) && s.tensors.length > 0 &&
    new Set(s.tensors.map(t => t.key)).size === s.tensors.length && s.tensors.every(t =>
      ["model_inputs", "hidden_concepts", "decision_inputs"].includes(t.coordinate_space) && Object.hasOwn(transforms, t.transform) &&
      t.axes.every(a => Object.hasOwn(axisNames, a.kind) && a.labels.every(x => typeof x === "string")) &&
      t.dtype === "torch.float32" && t.axes.length === t.shape.length && t.shape.length > 0 &&
      t.shape.every((n, i) => Number.isInteger(n) && n > 0 && t.axes[i].labels.length === n) &&
      t.values.length === t.shape.reduce((n, size) => n * size, 1) &&
      new Set(t.values.map(v => v.index.join(","))).size === t.values.length && t.values.every(v =>
        v.index.length === t.shape.length && v.index.every((n, i) => Number.isInteger(n) && n >= 0 && n < t.shape[i]) &&
        validScalar(v.raw) && validScalar(v.effective)));
}
function validPreview(p: NativePreview, s: NativeParameterSpec, edits: NativeEdit[]) {
  return p.preview_only === true && sameBinding(p.binding, s.binding) && JSON.stringify(p.bounds) === JSON.stringify(s.bounds) &&
    p.changes.length === edits.length && p.changed_count === p.changes.filter(x => x.changed).length &&
    p.changes.every((x, i) => {
      const e = edits[i];
      const cell = s.tensors.find(t => t.key === e.tensor_key)?.values.find(v => sameIndex(v.index, e.index));
      return cell && x.tensor_key === e.tensor_key && sameIndex(x.index, e.index) && x.expected_before === e.expected_before &&
        x.value === e.value && [x.raw_before, x.raw_after, x.effective_before, x.effective_after].every(validScalar) &&
        x.raw_before.bits === cell.raw.bits && x.effective_before.bits === cell.effective.bits &&
        decimalIdentity(x.raw_after.decimal) === decimalIdentity(e.value) && x.changed === (x.raw_before.bits !== x.raw_after.bits);
    });
}
export function matchesNativeCommit(revision: ExpertRevision, draft: NativeDraft, preview: NativePreview, id: string) {
  const a = revision.audit;
  return revision.schema_version === 3 && revision.kind === "native_parameter_edit" && a?.request_id === id &&
    ["ruflex.studio.native_parameter_edit/v1", "ruflex.studio.native_parameter_edit/v2"].includes(a.producer) && sameBinding(a.binding, draft.binding) &&
    revision.source_run_id === draft.binding.source_run_id && revision.parent_revision_id === draft.binding.revision_id &&
    revision.preprocessing_sha256 === draft.binding.preprocessing_sha256 && revision.split_identity === a.split_identity &&
    digest(revision.model_sha256) && revision.model_sha256 !== draft.binding.parent_model_sha256 &&
    JSON.stringify(revision.rules) === JSON.stringify(preview.bounds) && a.edits.length === draft.edits.length &&
    a.edits.every((saved,i) => {
      const e = draft.edits[i], change = preview.changes[i];
      return saved.tensor_key === e.tensor_key && sameIndex(saved.index,e.index) && saved.value === e.value &&
        saved.expected_before === e.expected_before && saved.after_bits === change.raw_after.bits &&
        saved.raw_before === change.raw_before.decimal && saved.raw_after === change.raw_after.decimal;
    });
}
function Value({value}: {value: NativeScalar}) {
  return <span>{value.decimal}</span>;
}

export function NativeParameterEditor(p: Selection) {
  return <Editor key={JSON.stringify([p.session, p.runId, p.revision, p.modelSha, p.preprocessingSha, p.readOnly])} {...p}/>;
}
function Editor(p: Selection) {
  const [spec, setSpec] = useState<NativeParameterSpec>();
  const [error, setError] = useState("");
  const [suggestion, setSuggestion] = useState<Suggestion>();
  const [loading, setLoading] = useState(false);
  const [tensorIdx, setTensor] = useState(0), [cellIdx, setCell] = useState(0);
  const [text, setText] = useState("");
  const [edits, setEdits] = useState<NativeEdit[]>([]);
  const [result, setResult] = useState<NativePreview>();
  const [busy, setBusy] = useState(false);
  const generation = useRef(0), lock = useRef(false);
  useEffect(() => () => {generation.current++;}, []);
  async function load() {
    if (spec || lock.current) return;
    const token = ++generation.current;
    lock.current = true; setLoading(true); setError("");
    try {
      const value = await studioApi.nativeParameterSpec(p.session, p.runId, p.revision);
      if (token !== generation.current) return;
      if (!validSpec(value, p)) throw Error(ui("Parameter specification mismatch.", "Спецификация не соответствует выбранной модели."));
      setSpec(value);
    } catch (failure) {
      if (token === generation.current) setError(ui("Could not load the specification. ", "Не удалось загрузить спецификацию. ") + String(failure));
    } finally {
      if (token === generation.current) {lock.current = false; setLoading(false);}
    }
  }
  function invalidate() {
    generation.current++; lock.current = false; setBusy(false); setResult(undefined); setError(""); setSuggestion(undefined);
  }
  const tensor = spec?.tensors[tensorIdx], cell = tensor?.values[cellIdx];
  function add() {
    if (!cell || !tensor || !decimalText.test(text)) return;
    invalidate();
    const edit = {tensor_key: tensor.key, index: cell.index, expected_before: cell.raw.bits, value: text};
    setEdits(old => [...old.filter(e => address(e) !== address(edit)), edit]);
    setText("");
  }
  async function preview() {
    if (!spec || !edits.length || lock.current || text) return;
    const token = ++generation.current;
    lock.current = true; setBusy(true); setResult(undefined); setError(""); setSuggestion(undefined);
    try {
      const value = await studioApi.previewNativeParameters(p.session, p.runId, {binding: spec.binding, edits});
      if (token !== generation.current) return;
      if (!validPreview(value, spec, edits)) throw Error(ui("Preview binding mismatch.", "Ответ не соответствует отправленному черновику."));
      setResult(value);
    } catch (failure) {
      if (token === generation.current) {
        setError(ui("Draft check failed. ", "Не удалось проверить черновик. ") + String(failure));
        const offer = failure instanceof ProductApiError && failure.status === 422 ?
          (failure.detail as {suggestion?: Suggestion} | null)?.suggestion : undefined;
        if (offer && Array.isArray(offer.index) && validScalar(offer.nearest) && edits.some(e =>
          e.tensor_key === offer.tensor_key && sameIndex(e.index,offer.index) && e.value === offer.value)) setSuggestion(offer);
      }
    } finally {
      if (token === generation.current) {lock.current = false; setBusy(false);}
    }
  }
  return <details className="native-parameter-editor" data-testid="native-parameter-editor">
    <summary data-ruflex-action="native_edit.open" onClick={() => void load()}>{ui("Native parameter draft", "Черновик параметров модели")}</summary>
    {loading && <p role="status">{ui("Loading verified parameters…", "Загрузка проверенных параметров…")}</p>}
    {error && <p role="alert">{error}</p>}
    {suggestion && <div>
      <p>{address({...suggestion,expected_before: ""})} · {suggestion.value} → {suggestion.nearest.decimal}</p>
      <button type="button" className="tool-button" data-ruflex-action="native_edit.nearest" onClick={() => {
        invalidate();
        setEdits(old => old.map(e => e.tensor_key === suggestion.tensor_key && sameIndex(e.index,suggestion.index)
          && e.value === suggestion.value ? {...e,value:suggestion.nearest.decimal} : e));
      }}>{ui("Use nearest float32", "Использовать ближайшее float32")}</button>
    </div>}
    {spec && tensor && cell && <>
      <p>{p.readOnly ? ui("Read-only project. ", "Проект открыт только для чтения. ") : ""}
        {ui("Edits stay in memory. Preview creates no version.", "Правки остаются в памяти. Предпросмотр не создаёт версию.")}</p>
      <details><summary>{ui("Model identity and bits", "Идентификаторы и точные биты")}</summary><p>{ui("Selected model", "Выбранная модель")} · {p.revision ?? ui("Original model", "Исходная модель")}<br/>
        SHA-256 · {spec.binding.parent_model_sha256}<br/>{ui("Structure", "Структура")} · {spec.binding.structure_sha256}<br/>{ui("Raw · 0x", "Исходное значение · 0x")}{cell.raw.bits} {ui("· Effective · 0x", "· Фактическое значение · 0x")}{cell.effective.bits}</p></details>
      <label>{ui("Editable tensor", "Редактируемый тензор")}
        <select data-ruflex-action="native_edit.tensor" value={tensorIdx} onChange={e => {
          invalidate(); setTensor(Number(e.target.value)); setCell(0); setText("");
        }}>{spec.tensors.map((t,i) => <option key={t.key} value={i}>{t.key}</option>)}</select></label>
      <p>{nativeParameterLabel(tensor.key)} · {tensor.dtype} [{tensor.shape.join(", ")}] · {tensor.coordinate_space === "model_inputs"
        ? ui("Preprocessed feature coordinates", "Координаты признаков после предобработки") + " (" + spec.normalization_mode + ")"
        : tensor.coordinate_space === "decision_inputs"
        ? ui("Decision layer inputs (transformed features and/or hidden concepts)", "Входы решающего слоя (преобразованные признаки и/или скрытые понятия)")
        : ui("Hidden concept coordinates", "Координаты скрытых понятий")}</p>
      <label>{ui("Scalar coordinate", "Координата скаляра")}
        <select data-ruflex-action="native_edit.index" value={cellIdx} onChange={e => {invalidate(); setCell(Number(e.target.value)); setText("");}}>
          {tensor.values.map((v,i) => <option key={i} value={i}>[{v.index.join(", ")}] · {v.index.map((n,j) => axisNames[tensor.axes[j].kind] + " · " + tensor.axes[j].labels[n]).join(" / ")}</option>)}
        </select></label>
      <p>{ui("Raw ·", "Исходное значение ·")} <Value value={cell.raw}/><br/>{ui("Effective (", "Фактическое значение (")}{transforms[tensor.transform]}) · <Value value={cell.effective}/></p>
      <label>{ui("New raw value", "Новое исходное значение")}
        <input data-ruflex-action="native_edit.value" type="text" maxLength={192} value={text} placeholder={cell.raw.decimal}
          onChange={e => {invalidate(); setText(e.target.value);}} /></label>
      <p>{ui("Use an exactly representable float32 decimal, for example 0.125.", "Введите точно представимое число float32, например 0.125.")}</p>
      <button type="button" className="tool-button" data-ruflex-action="native_edit.add" disabled={!decimalText.test(text) ||
        (edits.length >= 128 && !edits.some(e => e.tensor_key === tensor.key && sameIndex(e.index, cell.index)))} onClick={add}>
        {ui("Set draft value", "Внести в черновик")}</button>
      {edits.length > 0 && <ul>{edits.map(e => <li key={address(e)}>{address(e)} → {e.value}{" "}
        <button type="button" className="tool-button" data-ruflex-action="native_edit.remove" onClick={() => {
          invalidate(); setEdits(old => old.filter(other => other !== e));
        }}>{ui("Remove edit", "Убрать правку")}</button></li>)}</ul>}
      <button type="button" className="tool-button" data-ruflex-action="native_edit.preview" disabled={busy || !edits.length || !!text}
        onClick={() => void preview()}>{ui("Preview changes", "Проверить черновик")}</button>
      {busy && <p role="status">{ui("Checking…", "Проверка…")}</p>}
      {result && <section data-testid="native-edit-result">
        <h4>{ui("Preview only · unsaved", "Предпросмотр · не сохранён")}</h4>
        <p>{result.changed_count ? ui("Changed scalars", "Изменено скаляров") + " · " + result.changed_count :
          ui("No change in stored bits.", "Без изменений: исходные биты совпадают.")}
          {" · "}{ui("Retained output bounds", "Действующие границы прогноза")} · {result.bounds.length}</p>
        <dl>{result.changes.map(c => <div key={address(c)}><dt>{address(c)}{!c.changed && (" · " + ui("unchanged", "без изменений"))}</dt>
          <dd>{ui("Raw ·", "Исходное значение ·")} <Value value={c.raw_before}/> → <Value value={c.raw_after}/></dd>
          <dd>{ui("Effective ·", "Фактическое значение ·")} <Value value={c.effective_before}/> → <Value value={c.effective_after}/></dd></div>)}</dl>
        <details><summary>{ui("Exact bit changes", "Точные биты правок")}</summary>
          {result.changes.map(c => <p key={address(c)}>{address(c)}<br/>{ui("Raw · 0x", "Исходное значение · 0x")}{c.raw_before.bits} → 0x{c.raw_after.bits}
            <br/>{ui("Effective · 0x", "Фактическое значение · 0x")}{c.effective_before.bits} → 0x{c.effective_after.bits}</p>)}</details>
        <button type="button" className="tool-button" data-ruflex-action="native_edit.commit"
          disabled={p.readOnly || !p.canSave || !result.changed_count} onClick={() => {
            if (p.readOnly || !p.canSave || !p.onCommit || !result.changed_count) return;
            p.onCommit({binding: spec.binding, edits}, result);
            setResult(undefined);
          }}>{ui("Save as a separate version", "Сохранить отдельную версию")}</button>
      </section>}
    </>}
  </details>;
}
