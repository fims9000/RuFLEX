import type { DatasetState } from "../../api";
import type { StudioTheme } from "../../design/tokens";
import { ChartSurface } from "../../charts/ChartSurface";
import { ui } from "../../design/language";
import { previewScatter } from "./previewScatter";

export function DatasetPreviewPlot({ dataset, theme }: { dataset: DatasetState; theme: StudioTheme }) {
  const result = previewScatter(dataset);
  if (!result) return null;
  const binary = dataset.contract.task === "binary_classification";
  const labels = result.groups.map(group => group.label !== null ? `${ui("Class", "Класс")} ${group.label}` : binary ? ui("No target", "Цель не указана") : ui("Rows", "Строки"));
  return <div className="mint-preview-plot" data-testid="mint-dataset-preview-plot">
    <ChartSurface title={ui("Preview · numeric features", "Предпросмотр · числовые признаки")} theme={theme} option={{
      tooltip: { trigger: "item", renderMode: "richText" },
      legend: { type: "scroll", top: 4, data: labels },
      grid: { top: 44, left: 20, right: 26, bottom: 38, containLabel: true },
      xAxis: { type: "value", name: result.x, nameLocation: "middle", nameGap: 27, scale: true },
      yAxis: { type: "value", name: result.y, scale: true },
      series: result.groups.map((group, i) => ({ type: "scatter" as const, name: labels[i], symbol: ["circle", "rect", "triangle", "diamond"][i % 4], symbolSize: 9, data: group.data })),
    }}/>
    <p className="property-description">{ui(`Shown: ${result.count} of ${result.rows} preview rows with finite coordinates. Not a full-dataset or split statistic.`, `Показано: ${result.count} из ${result.rows} строк предпросмотра с конечными координатами. Не статистика полной выборки или разбиения.`)}</p>
  </div>;
}
