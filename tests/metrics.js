const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const {learnState,personalize,distance,words,renderScript}=vm.runInNewContext(
 ['ui/script.js','ui/learning.js','ui/adaptation.js'].map(p=>fs.readFileSync(p,'utf8')).join('\n')+'\n;({learnState,personalize,distance,words,renderScript})');
const load=path=>fs.readFileSync(path,'utf8').trim().split('\n').map(x=>JSON.parse(x));
const all=load('build/recognition.jsonl');
const norm=s=>s.normalize('NFC').replace(/[^\p{L}\p{M}\p{N}\s]/gu,'').trim().replace(/\s+/g,' ');
const before=load('build/original.jsonl');
console.log('reference matches',all.filter((r,i)=>r.hyp===before[i].hyp).length);
for(const gender of [0,1]){
 const rows=all.filter(r=>r.speaker===gender);
 assert.equal(rows.length,100);
 // Learn the first half only. Convert the Bengali labels for evaluation, not inference.
 const state=learnState(rows.slice(0,50).map(r=>({type:'review',from:renderScript(r.hyp,'bengali'),shown:renderScript(r.hyp,'bengali'),to:norm(r.ref)})));
 for(const [title,subset,personal] of [['full',rows,false],['held out',rows.slice(50),false],['adapted',rows.slice(50),true]]){
  let chars=0,errors=0,count=0,werr=0;
  for(const r of subset){
    const ref=norm(r.ref),raw=renderScript(r.hyp,'bengali'),hyp=norm(personal?personalize(raw,[],state):raw);
    chars+=[...ref].length;errors+=distance([...ref],[...hyp]);
    count+=words(ref).length;werr+=distance(words(ref),words(hyp));
  }
  console.log(gender,title,{chars,errors,count,werr,CER:(100*errors/chars).toFixed(1),WER:(100*werr/count).toFixed(1)});
 }
}
