import { strict as assert } from 'node:assert';
import { test } from 'node:test';
import { pairedRows, histogram, errorBox, hexbin, classCounts, probabilityCurves } from '../src/features/training/resultPlotMath.ts';
const pairs=(a,b,p=[])=>a.map((truth,index)=>({index,truth,prediction:b[index],probability:p[index]}));
test('Missing truth and nonfinite pairs are not manufactured',()=>{
  assert.deepEqual(pairedRows([{index:1,truth:null,prediction:7},{index:2,truth:2,prediction:3},{index:3,truth:Infinity,prediction:0},{index:4,truth:1,prediction:NaN}]),[{index:2,truth:2,prediction:3}]);
});
test('Both histograms use the same edges, max inclusive, conserved counts',()=>{
  assert.deepEqual(histogram(pairs([0,1,2,3,4],[4,4,3,2,0]),4),{edges:[0,1,2,3,4],truth:[1,1,1,2],prediction:[1,0,1,3]});
  assert.deepEqual(histogram(pairs([7,7],[7,7])),{edges:[7,7],truth:[2],prediction:[2]});
});
test('Errors have prediction-minus-truth sign, quartiles and real Tukey whiskers',()=>{
  assert.deepEqual(errorBox(pairs([10,10,10,10,10],[10,11,12,13,110])),{box:[0,1,2,3,3],outliers:[100]});
  assert.deepEqual(errorBox(pairs([3],[1])),{box:[-2,-2,-2,-2,-2],outliers:[]});
  assert.equal(errorBox([]),null);
});
test('Hexbin nearest centers are a genuine hexagonal lattice; all pairs counted once',()=>{
  const p=pairs([0,0,0.1,2,8,10,10],[0,0,0.1,6,1,10,10]);const h=hexbin(p,10);
  assert.equal(h.bins.reduce((n,b)=>n+b[2],0),p.length);
  assert(h.bins.some(b=>b[2]===3));assert(h.bins.some(b=>b[2]===2));
  const expected=new Map();
  for(const row of p){let best=Infinity,cell='';for(let q=-15;q<=15;q++)for(let r=-15;r<=15;r++){
    const x=h.radius*Math.sqrt(3)*(q+r/2),y=h.radius*1.5*r;
    const d=(row.truth-x)**2+(row.prediction-y)**2;if(d<best){best=d;cell=`${q}:${r}`;}}
    expected.set(cell,(expected.get(cell)||0)+1);}
  for(const [x,y,n] of h.bins){const r=Math.round(y/(h.radius*1.5));const q=Math.round(x/(h.radius*Math.sqrt(3))-r/2);assert.equal(n,expected.get(`${q}:${r}`));}
  assert.equal(hexbin(pairs([4,4],[4,4])).bins[0][2],2);
});
test('Binary distribution and confusion retain absent predicted class',()=>{
  assert.deepEqual(classCounts(pairs([0,1,1],[0,0,0])),{truth:[1,2],prediction:[3,0],matrix:[[1,0],[2,0]],count:3});
});
test('ROC and PR group score ties and never substitute hard labels',()=>{
  const p=pairs([1,0,1,0],[1,1,1,1],[.9,.8,.8,.6]);
  const expected={roc:[[0,0],[0,.5],[.5,1],[1,1]],pr:[[1,.5],[1,2/3],[.5,1],[0,1]]};
  assert.deepEqual(probabilityCurves(p),expected);
  assert.equal(probabilityCurves(pairs([0,1],[0,1])),null);
  assert.equal(probabilityCurves(pairs([1,1],[1,1],[.9,.8])),null);
  assert.equal(probabilityCurves(pairs([1,0],[1,0],[1.1,.4])),null);
  console.log('SCORE_CURVES_JSON='+JSON.stringify({truth:p.map(x=>x.truth),scores:p.map(x=>x.probability),hard_labels:p.map(x=>x.prediction),...expected}));
});

test('Readable rule export preserves the native identifiers, all learned parameters and role',async()=>{
  const {readableRules}=await import('../src/features/training/readableRules.ts');
  const structure={run_id:'run-id',model_artifact_sha256:'a'.repeat(64),role:'VALIDATION',row_count:4,rule_generation_mode:'prototype',scientific_note:'No causal inference',layers:[{name:'native',role:'decision',variables:[{name:'x',kind:'Gaussian',terms:['low'],centers:[.125],spreads:[.5]}],rule_count:1,output_names:['prediction'],rules:[{index:0,name:'r1',antecedents:[{variable:'x',term:'low'}],consequent:{bias:[.7],weights:[[.123456789]]},gate_probability:.9,mean_normalized_weight:1,dominant_count:4}]}]};
  const text=readableRules(structure,true);assert(text.includes('ЕСЛИ x есть low'));assert(text.includes('0.123456789'));assert(text.includes('VALIDATION'));assert(text.includes(structure.model_artifact_sha256));assert(text.includes('0.125'));assert(text.includes('run-id'));assert(readableRules(structure,false).includes('IF x is low'));
});

test('Unrepresentable numeric ranges do not manufacture bins or error summaries',()=>{
  const p=pairs([-1e308,1e308],[1e308,-1e308]);
  assert.throws(()=>histogram(p),RangeError);assert.throws(()=>hexbin(p),RangeError);assert.equal(errorBox(p),null);
});
