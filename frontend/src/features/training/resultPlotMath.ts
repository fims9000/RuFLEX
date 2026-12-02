/** Pure descriptive reductions of saved predictions. No inference or split access. */
export type PlotRow = { index: number; truth: number | null; prediction: number; probability?: number | null };
export type Pair = { index: number; truth: number; prediction: number; probability?: number | null };
export type Curve = {roc: number[][]; pr: number[][]};

export function pairedRows(rows: PlotRow[]): Pair[] {
  return rows.filter((r): r is Pair => r.truth !== null && Number.isFinite(r.truth) && Number.isFinite(r.prediction) && Number.isFinite(r.index));
}

function extent(values: number[]): [number, number] {
  if (!values.length) throw new Error("Empty numeric evidence");
  return values.reduce<[number, number]>(([lo,hi], v) => [Math.min(lo,v),Math.max(hi,v)], [values[0],values[0]]);
}
export function histogram(pairs: Pair[], bins=30) {
  if (!pairs.length) return {edges: [], truth: [], prediction: []};
  if (!Number.isInteger(bins) || bins < 1) throw new Error("Invalid histogram bin count");
  const [lo, hi] = extent(pairs.flatMap(p => [p.truth, p.prediction]));
  if (lo === hi) return {edges:[lo,hi],truth:[pairs.length],prediction:[pairs.length]};
  // Common edges for both distributions; the last bin includes its upper edge.
  const span=hi-lo;
  if(!Number.isFinite(span)||span/bins===0)throw new RangeError("Histogram range is not representable");
  const edges = Array.from({length:bins+1},(_,i)=>i===bins?hi:lo+span*(i/bins));
  if(edges.some((x,i)=>!Number.isFinite(x)||(i>0&&x<=edges[i-1])))throw new RangeError("Histogram edges are not representable");
  const a=Array<number>(bins).fill(0), b=Array<number>(bins).fill(0);
  const index=(x:number)=>Math.min(bins-1,Math.max(0,Math.floor((x-lo)/(hi-lo)*bins)));
  pairs.forEach(p=>{a[index(p.truth)]++;b[index(p.prediction)]++;});
  return {edges,truth:a,prediction:b};
}

export function quantile(sorted: number[], q: number): number {
  const i=(sorted.length-1)*q, j=Math.floor(i), t=i-j;
  return sorted[j]*(1-t)+sorted[Math.min(j+1,sorted.length-1)]*t;
}
export function errorBox(pairs: Pair[]) {
  const sorted=pairs.map(p=>p.prediction-p.truth).sort((a,b)=>a-b);
  if (!sorted.length || sorted.some(x=>!Number.isFinite(x))) return null;
  const q1=quantile(sorted,.25), median=quantile(sorted,.5), q3=quantile(sorted,.75), iqr=q3-q1;
  const lower=q1-1.5*iqr, upper=q3+1.5*iqr;
  if (![q1,median,q3,lower,upper].every(Number.isFinite))return null;
  const inside=sorted.filter(x=>x>=lower&&x<=upper);
  return {box:[inside[0],q1,median,q3,inside[inside.length-1]],outliers:sorted.filter(x=>x<lower||x>upper)};
}

// Pointy-top regular hexagons in the common truth/prediction coordinate space.
// Cube rounding assigns every point to precisely one nearest hexagon, even at
// ties (fixed branch order). Counts are conserved; color represents raw count.
function axialRound(q: number,r: number): [number,number] {
  const s=-q-r; let a=Math.round(q),b=Math.round(r),c=Math.round(s);
  const da=Math.abs(a-q),db=Math.abs(b-r),dc=Math.abs(c-s);
  if(da>db&&da>dc)a=-b-c;else if(db>dc)b=-a-c;else c=-a-b;
  return [a,b];
}
export function hexbin(pairs: Pair[], resolution=30) {
  if(!pairs.length)return {radius:1,bounds:[0,1] as [number,number],bins:[] as number[][]};
  if(!Number.isInteger(resolution)||resolution<1)throw new Error("Invalid hexbin resolution");
  const [lo,hi]=extent(pairs.flatMap(p=>[p.truth,p.prediction]));
  const span=hi-lo || Math.max(Math.abs(lo)*.1,1);
  const radius=span/(Math.sqrt(3)*resolution);
  if(!Number.isFinite(radius)||radius<=0||!Number.isFinite(lo-2*radius)||!Number.isFinite(hi+2*radius))throw new RangeError("Hexbin range is not representable");
  const cells=new Map<string,{q:number;r:number;count:number}>();
  for(const p of pairs){
    const x=(p.truth-lo)/radius,y=(p.prediction-lo)/radius;
    const [q,r]=axialRound(Math.sqrt(3)/3*x-y/3,2*y/3);
    const key=`${q}:${r}`,existing=cells.get(key);
    if(existing)existing.count++;else cells.set(key,{q,r,count:1});
  }
  return {radius,bounds:[lo-2*radius,hi+2*radius] as [number,number],bins:[...cells.values()].map(({q,r,count})=>[lo+radius*Math.sqrt(3)*(q+r/2),lo+radius*1.5*r,count])};
}

export function classCounts(pairs: Pair[]) {
  const truth=[0,0],prediction=[0,0],matrix=[[0,0],[0,0]];
  let count=0;
  for(const p of pairs){if((p.truth!==0&&p.truth!==1)||(p.prediction!==0&&p.prediction!==1))continue;truth[p.truth]++;prediction[p.prediction]++;matrix[p.truth][p.prediction]++;count++;}
  return {truth,prediction,matrix,count};
}

/** Raw scores must be actual stored probabilities. Never fall back to labels.
 * Tie groups are atomic. All labelled cases must have a valid probability.
 * ROC starts at (0,0); PR includes the no-positive-predictions endpoint.
 * PR order is decreasing recall, matching sklearn precision_recall_curve.
 */
export function probabilityCurves(pairs: Pair[]): Curve | null {
  if(!pairs.length || pairs.some(p=>(p.truth!==0&&p.truth!==1)||p.probability==null||!Number.isFinite(p.probability)||p.probability<0||p.probability>1))return null;
  const positives=pairs.filter(p=>p.truth===1).length,negatives=pairs.length-positives;
  if(!positives||!negatives)return null;
  const sorted=[...pairs].sort((a,b)=>b.probability!-a.probability!);
  const roc=[[0,0]],pr=[[0,1]];let tp=0,fp=0;
  for(let i=0;i<sorted.length;){const p=sorted[i].probability;let j=i;while(j<sorted.length&&sorted[j].probability===p){if(sorted[j].truth===1)tp++;else fp++;j++;}roc.push([fp/negatives,tp/positives]);pr.push([tp/positives,tp/(tp+fp)]);i=j;}
  return {roc,pr:pr.reverse()};
}
