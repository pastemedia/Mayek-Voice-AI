const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const input=new Float32Array(160000);
for(let i=0;i<input.length;i++)input[i]=(i%16000<8000) ? 0.2 : 0;
const times=[[],[]];
const classes=[process.argv[2],'ui/learning.js'].map(p=>vm.runInNewContext(fs.readFileSync(p,'utf8')+';PhraseDetector'));
for(let n=0;n<8;n++){
 for(const j of [n%2,1-n%2]){
  const start=process.cpuUsage();
  let count=0;
  const detector=new classes[j](()=>count++);
  for(let i=0;i<18;i++)detector.push(input);
  detector.flush();
  const used=process.cpuUsage(start);
  assert.equal(count,180);
  if(n)times[j].push((used.user+used.system)/1000);
 }
}
console.log(times.map(t=>t.sort((a,b)=>a-b)),times.map(t=>t[3]));
