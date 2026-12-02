import * as echarts from "echarts";

const common = { backgroundColor: "transparent", textStyle: { fontFamily: "Inter, Noto Sans, Segoe UI, system-ui, sans-serif", fontSize: 13 } };
export const chartThemeNames = { light: "ruflex-light", dark: "ruflex-dark" } as const;

export function registerChartThemes() {
  echarts.registerTheme(chartThemeNames.light, { ...common, color: ["#387C67", "#9A601E", "#526FA2", "#7650B5", "#A9456B", "#33757E"], textStyle: { ...common.textStyle, color: "#63766E" }, legend: { textStyle: { fontSize: 13, color: "#63766E" }, itemGap: 14 }, categoryAxis: { axisLine: { lineStyle: { color: "#84998D" } }, axisLabel: { color: "#63766E" }, splitLine: { lineStyle: { color: "#E0E9E3" } } }, valueAxis: { axisLabel: { color: "#63766E" }, splitLine: { lineStyle: { color: "#E0E9E3" } } }, tooltip: { backgroundColor: "#FFFFFF", borderColor: "#E0E9E3", textStyle: { color: "#20302B" } } });
  echarts.registerTheme(chartThemeNames.dark, { ...common, color: ["#8DCBB2", "#F1C17A", "#A4B4D9", "#C2AEF3", "#F2A5C3", "#83D3A7"], textStyle: { ...common.textStyle, color: "#AABFB4" }, legend: { textStyle: { fontSize: 13, color: "#AABFB4" }, itemGap: 14 }, categoryAxis: { axisLine: { lineStyle: { color: "#81988A" } }, axisLabel: { color: "#AABFB4" }, splitLine: { lineStyle: { color: "#35463E" } } }, valueAxis: { axisLabel: { color: "#AABFB4" }, splitLine: { lineStyle: { color: "#35463E" } } }, tooltip: { backgroundColor: "#222E2A", borderColor: "#35463E", textStyle: { color: "#E9F3ED" } } });
}
