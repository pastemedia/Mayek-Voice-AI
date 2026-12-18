// Model the backlog with a stalled worker, excluding the decoded AudioBuffer itself.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const listen=fs.readFileSync('ui/listen.js','utf8');
const context=vm.createContext({setTimeout,session:null});
const {PhraseDetector,feedImport}=vm.runInContext(fs.readFileSync('ui/learning.js','utf8')+'\n'+
 listen.slice(listen.indexOf('async function feedImport('),listen.indexOf('async function start(file)'))+
 '\n;({PhraseDetector,feedImport})',context);
async function main(){
 const pcm=new Float32Array(1800*16000).fill(.1);
 const s=context.session={queue:[]};
 let previousBytes=0,previousCount=0,started=false;
 const reference=new PhraseDetector(c=>{
   if(started){previousBytes+=c.pcm.byteLength;previousCount++}
   started=true;
 });
 for(let i=0;i<pcm.length;i+=160000)reference.push(pcm.subarray(i,i+160000));
 reference.flush();
 started=false;
 s.detector=new PhraseDetector(c=>{
   if(started)s.queue.push(c);
   started=true;
 });
 const work=feedImport(s,{numberOfChannels:1,getChannelData:()=>pcm});
 while(!s.resumeImport&&s.detector.pos<1800000)await new Promise(r=>setTimeout(r,1));
 const queuedBytes=s.queue.reduce((n,c)=>n+c.pcm.byteLength,0);
 assert.equal(s.queue.length,4);
 context.session=null;s.resumeImport();await work;
 console.log({previousCount,previousBytes,queuedCount:s.queue.length,queuedBytes});
}
main().catch(e=>{console.error(e);process.exitCode=1});
