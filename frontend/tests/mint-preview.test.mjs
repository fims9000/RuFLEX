import assert from 'node:assert/strict';
import {test} from 'node:test';
import {previewScatter} from '../src/features/data/previewScatter.ts';
const dataset = (preview, features=['x','z']) => ({profile:{columns:[{name:'x',semantic_type:'numeric'},{name:'z',semantic_type:'numeric'},{name:'id',semantic_type:'id'},{name:'c',semantic_type:'categorical'}]},contract:{feature_columns:features,target:'target',task:'binary_classification'},preview});
test('Mint scatter uses only the saved, displayed preview and declared numeric model features',()=>{
 const rows=Array.from({length:14},(_,i)=>({x:i,z:i*2,target:i%2,id:i,c:'a'}));
 const data=dataset(rows,['id','c','z','x']);const before=JSON.stringify(data);
 const result=previewScatter(data);assert.equal(result.x,'z');assert.equal(result.y,'x');assert.equal(result.rows,12);assert.equal(result.count,12);
 assert.deepEqual(result.groups.map(g=>[g.label,g.data.length]),[['0',6],['1',6]]);assert.equal(JSON.stringify(data),before);
});
test('Mint scatter excludes missing/nonfinite coordinates instead of fabricating zeros',()=>{
 const result=previewScatter(dataset([{x:0,z:1,target:0},{x:null,z:2,target:1},{x:3,z:Infinity,target:1},{x:'4',z:3,target:1},{x:4,z:5,target:null}]));
 assert.equal(result.count,2);assert.deepEqual(result.groups,[{label:'0',data:[[0,1]]},{label:null,data:[[4,5]]}]);
 assert.equal(previewScatter(dataset([{x:1,z:2,target:1}],['x','id'])),null);
});
test('Mint scatter regression does not group by target values',()=>{
 const d=dataset([{x:1,z:2,target:10},{x:2,z:3,target:20}]);d.contract.task='regression';
 assert.deepEqual(previewScatter(d).groups,[{label:null,data:[[1,2],[2,3]]}]);
});
