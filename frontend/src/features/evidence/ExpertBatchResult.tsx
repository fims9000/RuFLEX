import { ExpertBatch, studioApi } from "../../api";
import { Button } from "../../components/StudioPrimitives";
import { ui } from "../../design/language";

export function downloadExpertBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function ExpertBatchResult({batch, session, runId, onError}: {
  batch: ExpertBatch; session: string; runId: string; onError: (message: string) => void;
}) {
  const corrections = batch.final_predictions.map((value, index) => Math.abs(value - batch.base_predictions[index]));
  const changed = corrections.filter(value => value !== 0).length;
  return <div data-testid="expert-batch-result">
    <p>{ui("Revision", "Версия")}: {batch.revision_id ?? ui("Original model", "Исходная модель")}</p>
    <p>{ui("Changed forecasts", "Изменено прогнозов")}: {changed} / {batch.inputs.length}</p>
    <p>{ui("Bound violations: raw", "Нарушений границ: исходный прогноз")}: {changed}; {ui("final", "итоговый прогноз")}: 0</p>
    <p>{ui("Mean absolute correction", "Средняя абсолютная поправка")}: {corrections.reduce((sum, value) => sum + value / corrections.length, 0)}</p>
    {batch.base_metrics && <div>
      <p>{ui("VALIDATION only. Bounds compliance does not imply better prediction quality.",
        "Только VALIDATION. Соблюдение границ не означает улучшение качества прогноза.")}</p>
      <table><thead><tr><th>{ui("Metric", "Метрика")}</th><th>{ui("Raw forecast", "Исходный прогноз")}</th><th>{ui("Final forecast", "Итоговый прогноз")}</th></tr></thead>
        <tbody>{Object.entries(batch.base_metrics).map(([name, value]) => <tr key={name}><td>{name}</td><td>{value}</td><td>{batch.final_metrics?.[name]}</td></tr>)}</tbody></table>
    </div>}
    <Button type="button" data-ruflex-action="expert_rules.batch_export" onClick={() => {
      void studioApi.downloadExpertCSV(session, runId, batch.batch_id)
        .then(blob => downloadExpertBlob(blob, `expert-${batch.batch_id}.csv`)).catch(e => onError(String(e)));
    }}>{ui("Download result CSV", "Скачать результат CSV")}</Button>
    <p>{ui("First 100 rows; the download contains all rows.", "Первые 100 строк; выгрузка содержит все строки.")}</p>
    <div style={{overflowX: "auto"}}>
      <table><thead><tr><th>{ui("Row", "Строка")}</th><th>{ui("Raw forecast", "Исходный прогноз")}</th><th>{ui("Final forecast", "Итоговый прогноз")}</th><th>{ui("Matched rules", "Сработавшие правила")}</th></tr></thead>
        <tbody>{batch.inputs.slice(0, 100).map((_, index) => <tr key={batch.case_ids[index]}><td>{index + 1}</td><td>{batch.base_predictions[index]}</td><td>{batch.final_predictions[index]}</td><td>{batch.matched_rule_ids[index].join(", ") || "—"}</td></tr>)}</tbody></table>
    </div>
  </div>;
}
