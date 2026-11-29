import {useEffect, useRef, useState} from "react";
import {InitSettings, InitCatalog, InitReceipt, InitDraft, InitFitRequest, NativeEdit, NativeScalar,
  ProductApiError, studioApi} from "../../api";
import {ui} from "../../design/language";

type Props = {
  session: string; storage: string; settings: InitSettings; readOnly: boolean; canFit: boolean;
  fitSettings: Omit<InitFitRequest, keyof InitSettings | "request_id" | "initialization_artifact_sha256">;
  active: boolean;
  start: (request: InitFitRequest) => void;
};
type Change = {tensor_key: string; index: number[]; effective_before: NativeScalar; effective_after: NativeScalar; original_before?: number | null; original_after?: number | null};
type Preview = {changes: Change[]; changed_count: number};
type Suggestion = {tensor_key: string; index: number[]; value: string; nearest: NativeScalar};
const address = (entry: {tensor_key: string; index: number[]}) => [entry.tensor_key, ...entry.index].join("/");
const wireNumber = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

export function NativeInitialization({session, storage, settings, readOnly, canFit, fitSettings, active, start}: Props) {
  const [catalog, setCatalog] = useState<InitCatalog>();
  const [index, setIndex] = useState(0), [value, setValue] = useState("");
  const [edits, setEdits] = useState<NativeEdit[]>([]);
  const [preview, setPreview] = useState<Preview>();
  const [offer, setOffer] = useState<Suggestion>();
  const [saved, setSaved] = useState<InitReceipt[]>([]);
  const [receipt, setReceipt] = useState<InitReceipt>();
  const [busy, setBusy] = useState(false), [error, setError] = useState("");
  const alive = useRef(false), locked = useRef(false);
  const cell = catalog?.cells[index];
  const receiptKey = storage + ":receipt";

  useEffect(() => {
    alive.current = true;
    try {
      const savedSha = localStorage.getItem(receiptKey);
      void studioApi.savedInitializations(session, settings).then(results => {
        if (alive.current) { setSaved(results); setReceipt(results.find(item => item.sha256 === savedSha)); }
      }).catch(reason => { if (alive.current) setError(String(reason)); });
    } catch { setError(ui("Could not reopen initialization.", "Не удалось восстановить начальные параметры.")); }
    return () => { alive.current = false; };
  }, [session, receiptKey]);

  async function operation(action: () => Promise<void>) {
    if (locked.current) return;
    locked.current = true; setBusy(true); setError("");
    try { await action(); }
    catch (reason) { if (alive.current) setError(String(reason)); }
    finally { locked.current = false; if (alive.current) setBusy(false); }
  }

  function invalidate() { setPreview(undefined); setOffer(undefined); setError(""); }
  function draft(): InitDraft | undefined { return catalog && {binding: catalog.binding, edits, settings}; }
  const cellName = (entry: typeof cell) => entry && `${entry.feature} · ${entry.term} · ${entry.parameter === "center"
    ? ui("center", "центр") : ui("width", "ширина")}`;
  return <details className="training-details native-parameter-editor" data-testid="native-initialization">
    <summary>{ui("Gaussian initialization before first training", "Начальные параметры Гаусса")}</summary>
    <p>{ui("Coordinates after TRAIN preprocessing. Raw width is converted by the Gaussian model.",
      "Координаты после предобработки TRAIN. Ширина вычисляется моделью из внутреннего параметра.")}</p>
    <button type="button" data-ruflex-action="init.catalog" disabled={busy || active}
      onClick={() => void operation(async () => {
        const result = await studioApi.initializationCatalog(session, settings);
        if (alive.current) { setCatalog(result); setIndex(0); setEdits([]); setValue(""); invalidate(); }
      })}>{ui("Open initial parameters", "Открыть начальные параметры")}</button>
    {cell && <fieldset disabled={busy || active}>
      <label>{ui("Gaussian parameter", "Параметр Гаусса")}
        <select value={index} data-ruflex-action="init.select" onChange={e => {setIndex(Number(e.currentTarget.value)); setValue("");}}>
          {catalog.cells.map((entry,i) => <option key={address(entry)} value={i}>{cellName(entry)}</option>)}
        </select>
      </label>
      <p>{ui("Model scale", "Шкала модели")} · {cell.effective.decimal}</p>
      {cell.original_units !== null && <p>{ui("Original scale (reference)", "Исходная шкала (справочно)")} · {cell.original_units}</p>}
      {cell.parameter === "width" && <p>{ui("Internal width parameter", "Внутренний параметр ширины")} · {cell.raw.decimal}</p>}
      <label>{cell.parameter === "width" ? ui("New internal width parameter", "Новый внутренний параметр ширины") : ui("New center", "Новый центр")}
        <input type="text" maxLength={192} value={value} data-ruflex-action="init.value"
          onChange={e => {setValue(e.currentTarget.value); invalidate();}} />
      </label>
      <button type="button" data-ruflex-action="init.set" disabled={!wireNumber.test(value)} onClick={() => {
        if (!wireNumber.test(value)) return;
        invalidate();
        const edit = {tensor_key: cell.tensor_key, index: cell.index, expected_before: cell.raw.bits, value};
        setEdits(previous => [...previous.filter(item => address(item) !== address(edit)), edit]); setValue("");
      }}>{ui("Add to draft", "Внести в черновик")}</button>
      <ul>{edits.map(edit => <li key={address(edit)}>{cellName(catalog.cells.find(entry => address(entry) === address(edit)))} → {edit.value}</li>)}</ul>
      <button type="button" data-ruflex-action="init.preview" disabled={!edits.length || !!value} onClick={() => {
        const input = draft(); if (!input) return;
        invalidate();
        void operation(async () => {
          try { const result = await studioApi.initializationPreview(session,input); if (alive.current) setPreview(result); }
          catch (reason) {
            if (alive.current && reason instanceof ProductApiError && reason.status === 422) {
              const candidate = (reason.detail as {suggestion?: Suggestion} | null)?.suggestion;
              if (candidate && input.edits.some(edit => address(edit) === address(candidate) && edit.value === candidate.value)) setOffer(candidate);
            }
            throw reason;
          }
        });
      }}>{ui("Preview", "Проверить черновик")}</button>
      {offer && <div><p>{offer.value} → {offer.nearest.decimal}</p>
        <button type="button" data-ruflex-action="init.nearest" onClick={() => {
          setEdits(items => items.map(item => address(item) === address(offer) ? {...item,value:offer.nearest.decimal} : item));
          invalidate();
        }}>{ui("Use nearest float32", "Использовать ближайшее float32")}</button></div>}
      {preview && <div data-testid="initialization-preview">
        <p>{ui("Preview before training", "Предпросмотр до обучения")}</p>
        <ul>{preview.changes.map(change => <li key={address(change)}>
          {cellName(catalog.cells.find(entry => address(entry) === address(change)))} · {change.effective_before.decimal} → {change.effective_after.decimal}
          {change.original_before != null && change.original_after != null && <p>
            {ui("Original scale (reference)", "Исходная шкала (справочно)")} · {change.original_before} → {change.original_after}
          </p>}
        </li>)}</ul>
        <button type="button" data-ruflex-action="init.commit" disabled={readOnly || !preview.changed_count}
          onClick={() => {
            const input = draft(); if (!input || readOnly) return;
            void operation(async () => {
              const result = await studioApi.saveInitialization(session,input);
              if (alive.current) { localStorage.setItem(receiptKey,result.sha256); setReceipt(result);
                setSaved(items => [...items.filter(item => item.sha256 !== result.sha256),result]); }
            });
          }}>{ui("Save initial parameters", "Сохранить начальные параметры")}</button>
      </div>}
    </fieldset>}
    {saved.length > 0 && <label>{ui("Saved initial parameters", "Сохранённые начальные параметры")}
      <select data-ruflex-action="init.saved" value={receipt?.sha256 ?? ""} disabled={active || busy} onChange={event => {
        const next = saved.find(item => item.sha256 === event.currentTarget.value);
        setReceipt(next);
        if (next) localStorage.setItem(receiptKey,next.sha256); else localStorage.removeItem(receiptKey);
      }}>
        <option value="">{ui("Select an initialization", "Выберите начальные параметры")}</option>
        {saved.map((item,i) => <option key={item.sha256} value={item.sha256}>
          {ui("Saved initialization", "Сохранённый набор")} {i+1}
        </option>)}
      </select>
    </label>}
    {receipt && <div data-testid="initialization-saved">
      <p>{ui("Saved initial parameters selected", "Выбраны сохранённые начальные параметры")}</p>
      <details><summary>{ui("Technical details", "Технические сведения")}</summary><p>{receipt.sha256}</p></details>
      <button type="button" data-ruflex-action="init.fit" disabled={busy || active || readOnly || !canFit}
        onClick={() => start({...settings,...fitSettings,request_id:crypto.randomUUID(),initialization_artifact_sha256:receipt.sha256})}>
        {ui("Train with saved initial parameters", "Обучить с сохранёнными начальными параметрами")}</button>
    </div>}
    {error && <p role="alert">{error}</p>}
  </details>;
}
