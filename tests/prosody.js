const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const {pauseMs,durationFrames,finishAudio,sentenceTiming,pitchCurve,prepare}=vm.runInNewContext(
 ['script','learning','fit','adaptation','normalize','prosody'].map(n=>fs.readFileSync('ui/'+n+'.js','utf8')).join('\n')+
 '\n;({pauseMs,durationFrames,finishAudio,sentenceTiming,pitchCurve,prepare})');
for(const speaker of [0,1]){
 const opt={speaker,speed:1,pause:300,natural:true};
 assert.ok(pauseMs('a,',opt)<pauseMs('a.',opt));
 assert.ok(pauseMs('a.',opt)<pauseMs('a?',opt));
 assert.equal(pauseMs('a,',{...opt,natural:false}),300);
 assert.equal(sentenceTiming('a',speaker,2000),.9);
 assert.equal(sentenceTiming('abc',speaker,1),1.1);
 assert.deepEqual([...durationFrames([10,9,8],'ab?',{...opt,natural:false})],[10,9,8]);
 assert.ok(durationFrames([1000,0,8],'ab?',opt).every(x=>x>=1&&x<=75));
}
const commaCurve=pitchCurve('খুরুমজরি, ঐ মণিপুরদা লৈ,', {pitch:1,natural:true});
assert.ok(commaCurve.at(-1)>1);
const declCurve=pitchCurve('খুরুমজরি ঐ মণিপুরদা লৈ.', {pitch:1,natural:true});
assert.ok(declCurve[0]>declCurve.at(-1));
const audio=finishAudio(Float32Array.from({length:10000},(_,i)=>Math.sin(i*.1)),4,true);
assert.ok(audio.every(x=>Math.abs(x)<32767));
assert.equal(Math.abs(audio[0])+Math.abs(audio.at(-1)),0);
assert.throws(()=>finishAudio(new Float32Array(500),1,true),/No speech/);
assert.match(prepare('ꯃꯅꯤꯄꯨꯔ꯫',{}),/মণিপুর\./);
assert.equal(prepare('মণিপুর।',{}),'মণিপুর.');
console.log('Pacing, audio levels and narration normalization passed.');
