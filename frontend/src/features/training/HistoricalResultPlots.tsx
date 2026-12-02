import { useMemo, useState } from "react";
import type { EChartsOption, CustomSeriesOption } from "echarts";
import { ChartSurface } from "../../charts/ChartSurface";
import type { StudioTheme } from "../../design/tokens";
import { ui } from "../../design/language";
import { formatEvidenceNumber } from "./formatEvidenceNumber";
import { pairedRows, histogram, errorBox, hexbin, classCounts, probabilityCurves, type PlotRow, type Pair } from "./resultPlotMath";

type Plot = "index" | "xy" | "hexbin" | "histogram" | "box" | "residual" | "classes" | "confusion" | "roc" | "pr";
const title = (p: Plot) => ({index:ui("Actual and predicted by index", "Факт и прогноз по индексу"),xy:ui("Actual vs predicted", "Факт — прогноз"),hexbin:ui("Hexbin density (count)", "Hexbin · плотность пар (число)"),histogram:ui("Value distributions", "Гистограммы распределений"),box:ui("Error boxplot (Tukey)", "Boxplot ошибок (Тьюки)"),residual:ui("Residuals vs predictions", "Остатки — прогноз"),classes:ui("Class counts", "Распределение по классам"),confusion:ui("Confusion matrix", "Матрица ошибок"),roc:ui("ROC · raw probability", "ROC · исходная вероятность"),pr:ui("Precision–recall · raw probability", "Precision–Recall · исходная вероятность")})[p];
const base = {tooltip:{trigger:"item" as const}, grid:{left:68,right:35,top:45,bottom:58}};
const axis = (name:string) => ({type:"value" as const,name,nameLocation:"middle" as const,nameGap:34,scale:true});
const actual = () => ui("Actual", "Факт"), predicted = () => ui("Prediction", "Прогноз");

function optionFor(plot: Plot, pairs: Pair[], classification: boolean): EChartsOption | null {
  if(!pairs.length)return null;
  if(classification && classCounts(pairs).count!==pairs.length)return null;
  if(plot==="index")return {...base,legend:{},xAxis:axis(ui("Source row / index", "Строка / индекс")),yAxis:classification?{...axis(ui("Class", "Класс")),min:0,max:1,interval:1}:axis(ui("Value", "Значение")),series:[{type:"scatter",name:actual(),symbolSize:7,data:pairs.map(p=>[p.index,p.truth])},{type:"scatter",name:predicted(),symbol:"diamond",symbolSize:8,data:pairs.map(p=>[p.index,p.prediction])}]};
  if(plot==="xy"){
    const h=hexbin(pairs);return {...base,legend:{},xAxis:{...axis(actual()),min:h.bounds[0],max:h.bounds[1]},yAxis:{...axis(predicted()),min:h.bounds[0],max:h.bounds[1]},series:[{type:"scatter",name:ui("Pairs", "Пары"),data:pairs.map(p=>[p.truth,p.prediction])},{type:"line",name:"y = x",symbol:"none",lineStyle:{type:"dashed"},data:[[h.bounds[0],h.bounds[0]],[h.bounds[1],h.bounds[1]]]}]};
  }
  if(plot==="hexbin"){
    const h=hexbin(pairs), max=h.bins.reduce((n,b)=>Math.max(n,b[2]),1);
    const series: CustomSeriesOption={type:"custom",coordinateSystem:"cartesian2d",name:ui("Count", "Количество"),dimensions:[actual(),predicted(),ui("Count", "Количество")],encode:{x:0,y:1,tooltip:[0,1,2]},data:h.bins,renderItem:(_params,api)=>{
      const x=Number(api.value(0)), y=Number(api.value(1));
      const points=Array.from({length:6},(_,k)=>{const a=(30+k*60)*Math.PI/180;return api.coord([x+h.radius*Math.cos(a),y+h.radius*Math.sin(a)]);});
      return {type:"polygon",shape:{points},style:{fill:String(api.visual("color")),stroke:"none"}};
    }};
    return {...base,xAxis:{...axis(actual()),min:h.bounds[0],max:h.bounds[1]},yAxis:{...axis(predicted()),min:h.bounds[0],max:h.bounds[1]},visualMap:{min:1,max:Math.max(2,max),dimension:2,seriesIndex:0,orient:"horizontal",left:"center",top:0,inRange:{color:["#c5d6ff","#364fd4","#172774"]},text:[ui("More", "Больше"),"1"],calculable:false},series:[series,{type:"line",symbol:"none",lineStyle:{type:"dashed"},data:[[h.bounds[0],h.bounds[0]],[h.bounds[1],h.bounds[1]]],silent:true}]};
  }
  if(plot==="histogram"){
    const h=histogram(pairs);const f=(x:number)=>formatEvidenceNumber(x,3);
    return {...base,legend:{},grid:{...base.grid,bottom:85},tooltip:{trigger:"axis"},xAxis:{type:"category",data:h.truth.map((_,i)=>`${f(h.edges[i])}–${f(h.edges[i+1])}`),axisLabel:{rotate:45}},yAxis:{type:"value",name:ui("Count", "Количество"),minInterval:1},series:[{type:"bar",name:actual(),data:h.truth},{type:"bar",name:predicted(),data:h.prediction}]};
  }
  if(plot==="box"){
    const b=errorBox(pairs);if(!b)return null;
    return {...base,legend:{},xAxis:{type:"category",data:[ui("Prediction − actual", "Прогноз − факт")]},yAxis:axis(ui("Error", "Ошибка")),series:[{type:"boxplot",name:ui("Quartiles and whiskers", "Квартили и усы"),data:[b.box]},{type:"scatter",name:ui("Outliers", "Выбросы"),data:b.outliers.map(v=>[0,v])}]};
  }
  if(plot==="residual"&&pairs.some(p=>!Number.isFinite(p.prediction-p.truth)))return null;
  if(plot==="residual")return {...base,xAxis:axis(predicted()),yAxis:axis(ui("Prediction − actual", "Прогноз − факт")),series:[{type:"scatter",symbolSize:7,data:pairs.map(p=>[p.prediction,p.prediction-p.truth]),markLine:{symbol:"none",data:[{yAxis:0}]}}]};
  if(plot==="classes"){
    const c=classCounts(pairs);return {...base,legend:{},xAxis:{type:"category",data:["0","1"],name:ui("Class", "Класс")},yAxis:{type:"value",minInterval:1,name:ui("Count", "Количество")},series:[{type:"bar",name:actual(),data:c.truth},{type:"bar",name:predicted(),data:c.prediction}]};
  }
  if(plot==="confusion"){
    const c=classCounts(pairs);return {...base,xAxis:{type:"category",data:["0","1"],name:predicted()},yAxis:{type:"category",data:["0","1"],name:actual(),inverse:true},visualMap:{min:0,max:Math.max(1,...c.matrix.flat()),show:false,inRange:{color:["#dde5ff","#364fd4"]}},series:[{type:"heatmap",data:c.matrix.flatMap((row,y)=>row.map((n,x)=>[x,y,n])),label:{show:true,color:"#111827",backgroundColor:"rgba(255,255,255,.88)",padding:3}}]};
  }
  const curves=probabilityCurves(pairs);if(!curves)return null;
  return {...base,xAxis:{...axis(plot==="roc"?"FPR":ui("Recall", "Полнота")),min:0,max:1},yAxis:{...axis(plot==="roc"?"TPR":ui("Precision", "Точность")),min:0,max:1},series:[{type:"line",showSymbol:false,data:plot==="roc"?curves.roc:curves.pr},...(plot==="roc"?[{type:"line" as const,showSymbol:false,lineStyle:{type:"dashed" as const},data:[[0,0],[1,1]]}]:[])]};
}

export function HistoricalResultPlots({ rows, classification, external=false, source, theme }: {rows:PlotRow[];classification:boolean;external?:boolean;source:string;theme:StudioTheme}) {
  const [open,setOpen]=useState(false);const [selected,setSelected]=useState<Plot>("index");
  const plots:Plot[]=classification?["index","classes",...(external?["confusion","roc","pr"] as Plot[]:[])]:["index",...(external?["xy"] as Plot[]:[]),"hexbin","histogram","box","residual"];
  const current=plots.includes(selected)?selected:plots[0];
  const pairs=useMemo(()=>pairedRows(rows),[rows]);
  const option=useMemo(()=>{try{return open?optionFor(current,pairs,classification):null;}catch(e){if(e instanceof RangeError)return null;throw e;}},[open,current,pairs,classification]);
  return <details className="comparison-card" data-testid="historical-result-plots" onToggle={event=>setOpen(event.currentTarget.open)}>
    <summary><strong>{ui("Additional result plots", "Дополнительные графики результатов")}</strong></summary>
    <p data-testid="result-plot-source">{source} · {pairs.length}/{rows.length} {ui("paired rows", "пар факт–прогноз")}. {classification&&ui("Raw classes at the native 0.5 cutoff; not the selected threshold policy.", "Исходные классы при пороге 0,5; не выбранная пороговая политика.")}</p>
    <p className="property-description">{ui("Uses only saved results. No model fit, dataset replay, or final TEST access. Missing truth is not replaced.", "Только сохранённые результаты. Без обучения, повторного доступа к датасету и итоговому TEST. Отсутствующие фактические значения не подменяются.")}</p>
    {open && <><label className="field-label">{ui("Result plot", "График результата")}<select aria-label={ui("Result plot", "График результата")} value={current} onChange={event=>setSelected(event.target.value as Plot)}>{plots.map(p=><option key={p} value={p}>{title(p)}</option>)}</select></label>
    {option ? <ChartSurface theme={theme} title={title(current)} option={option}/> : <p role="status" data-testid="result-plot-unavailable">{ui("Insufficient paired finite values, classes with saved probabilities, or representable numeric range. Chart not available.", "Недостаточно пар конечных значений или классов с сохранёнными вероятностями либо шкала вне числового диапазона. График недоступен.")}</p>}
    {current==="hexbin"&&option&&<p>{ui("Each hexagon counts actual/predicted pairs; no smoothing. The dashed line is y = x.", "В каждом шестиугольнике число пар факт–прогноз, без сглаживания. Пунктир — y = x.")}</p>}
    {current==="box"&&option&&<p>{ui("Quartiles use linear interpolation; whiskers reach observed values within 1.5 IQR. Individual outliers are shown.", "Квартили с линейной интерполяцией; усы до наблюдаемых значений в пределах 1,5 IQR. Выбросы показаны отдельно.")}</p>}
    </>}
  </details>;
}
