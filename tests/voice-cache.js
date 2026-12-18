const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync('ui/speech.js','utf8');
function runtime(isolated,cores){
 const ctx=vm.createContext({self:{crossOriginIsolated:isolated},navigator:{hardwareConcurrency:cores},
   URL,location:{href:'https://voice.local/speech.js'},importScripts(){},ort:{env:{wasm:{}}}});
 return vm.runInContext(source+`
   let calls=0;
   speak=async()=>new Float32Array(64000).fill(++calls);
   function finishAudio(x,volume){return x[0]*volume}
   ;({render,threads:ort.env.wasm.numThreads,cache:()=>[rendered.size,audioBytes,calls]})`,ctx);
}
(async()=>{
 assert.equal(runtime(false,8).threads,1);
 assert.equal(runtime(true,2).threads,1);
 const ctx=runtime(true,4);
 assert.equal(ctx.threads,2);
 const opt={pitch:1,speed:1,speaker:0,natural:true,volume:1};
 const say=(name,options={})=>ctx.render(name,{},Object.assign({},opt,options));
 assert.equal(await say('a'),1);
 assert.equal(await say('a',{volume:.5,pause:800}),.5);
 assert.equal(await say('a',{speaker:1}),2);
 assert.equal(await say('a',{natural:false}),3);
 assert.equal(await say('a',{speed:1.2}),4);
 assert.equal(await say('a',{pitch:1.1}),5);
 assert.equal(await say('a',{target:[1]}),6);
 assert.equal(await say('a',{target:[1]}),7);
 assert.equal(await say('a'),1);
 for(let i=0;i<100;i++)await say(String(i));
 const [size,bytes]=ctx.cache();
 assert.ok(size<=96&&bytes<=8*1024*1024);
 assert.equal(await say('a'),108);
 console.log('Thread selection, voice isolation, volume, cache limits and eviction passed.');
})().catch(e=>{console.error(e);process.exitCode=1});
