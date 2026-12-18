// Run the actual import producer against a deliberately slow consumer.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const listen=fs.readFileSync('ui/listen.js','utf8');
const context=vm.createContext({setTimeout,session:null});
const {PhraseDetector,feedImport}=vm.runInContext(fs.readFileSync('ui/learning.js','utf8')+'\n'+
 listen.slice(listen.indexOf('async function feedImport('),listen.indexOf('async function start(file)'))+
 '\n;({PhraseDetector,feedImport})',context);

async function run(cancel){
 const n=16000*90;
 const left=new Float32Array(n),right=new Float32Array(n);
 // Alternating short utterances followed by continuous speech and a final partial phrase.
 for(let i=0;i<n;i++)if(i%11200<3200||i>=n/2)right[i]=.2;
 const expected=[];
 const reference=new PhraseDetector(c=>expected.push(c));
 reference.push(right.map(x=>x/2));reference.flush();
 let peak=0;
 const s=context.session={queue:[],detector:new PhraseDetector(c=>{
   s.queue.push(c);peak=Math.max(peak,s.queue.length);
 })};
 const seen=[];
 const consumer=setInterval(()=>{
   if(!s.resumeImport)return;
   if(cancel)context.session=null;
   else seen.push(s.queue.shift());
   s.resumeImport();
 },1);
 try{
   await feedImport(s,{numberOfChannels:2,getChannelData:i=>i?right:left});
 }finally{clearInterval(consumer)}
 if(cancel){assert.equal(context.session,null);assert.equal(peak,4);return}
 s.detector.flush();seen.push(...s.queue);
 assert.ok(peak<=4);
 assert.equal(seen.length,expected.length);
 seen.forEach((c,i)=>{
   assert.equal(c.start,expected[i].start);assert.equal(c.end,expected[i].end);
   assert.deepEqual(c.pcm,expected[i].pcm);
 });
 console.log({phrases:seen.length,peak,framesChecked:n/320});
}
run(false).then(()=>run(true)).catch(e=>{console.error(e);process.exitCode=1});
