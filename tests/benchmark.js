// Score the deployed Bengali rendering and simulate per-speaker review on earlier clips.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const {learnState,personalize,distance,words,renderScript,adaptedScript}=vm.runInNewContext(
 ['script','learning','fit','adaptation'].map(n=>fs.readFileSync('ui/'+n+'.js','utf8')).join('\n')+
 '\n;({learnState,personalize,distance,words,renderScript,adaptedScript})');
const read=path=>fs.readFileSync('build/'+path+'.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x));
const prior=read('recognition');
const recent=[0,1].flatMap(i=>read('pairs-3-'+i).slice(50));
assert.equal(prior.length,200);
assert.equal(recent.length,100);
const norm=s=>s.normalize('NFC').replace(/[^\p{L}\p{M}\p{N}\s]/gu,'').trim().replace(/\s+/g,' ');
const base=r=>renderScript(r.hyp,'bengali'),current=r=>adaptedScript(r.hyp,'bengali');
function score(rows,predict){
 let errors=0,total=0,characters=0,edits=0;
 for(const r of rows){
  const a=norm(r.ref),b=norm(predict(r));
  errors+=distance(words(a),words(b));total+=words(a).length;
  edits+=distance([...a],[...b]);characters+=[...a].length;
 }
 return {errors,total,edits,characters,accuracy:100*(1-errors/total)};
}
for(const group of [prior,recent]){
 const before=score(group,base),after=score(group,current);
 console.log(group.length,{before,after});
 assert.ok(after.errors<before.errors&&after.edits<before.edits);
}
const profiles=[0,1].map(speaker=>learnState(prior.filter(r=>r.speaker===speaker).map(r=>({
 type:'review',from:base(r),phraseFrom:current(r),shown:current(r),to:norm(r.ref)
}))));
console.log('After simulated reviews',score(recent,r=>{
 const state=profiles[r.speaker];
 return state.fixes.get(base(r))??personalize(current(r),[],state);
}));
