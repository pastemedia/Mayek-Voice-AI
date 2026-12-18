const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const {durationFrames,pitchCurve}=vm.runInNewContext(
 ['fit','prosody'].map(n=>fs.readFileSync('ui/'+n+'.js','utf8')).join('\n')+';({durationFrames,pitchCurve})');
const rows=JSON.parse(fs.readFileSync('build/tuning/timings.json'));
for(const speaker of [0,1]){
 const cases=rows.filter(r=>r.speaker===speaker);
 assert.equal(cases.length,100);
 const opt={speaker,natural:true,pitch:1,speed:1};
 const scores=['old','new'].map(key=>cases.reduce((total,r)=>{
    const frames=durationFrames(Float32Array.from(r[key]),r.line,opt).reduce((s,x)=>s+x,0);
    return total+Math.abs(frames*256/22050-r.span);
 },0)/cases.length);
 console.log(speaker,'mean absolute timing error in seconds after Studio controls',scores);
 assert.ok(scores[1]<=scores[0],'speaker '+speaker+' timing regressed');
 assert.ok(pitchCurve('test?',opt).at(-1)>1);
 assert.ok(pitchCurve('test.',opt).at(-1)<1);
 assert.ok(pitchCurve('test.',{...opt,pitch:1.1}).every(x=>x>1));
}
