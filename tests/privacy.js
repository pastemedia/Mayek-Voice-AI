const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--no-sandbox']});
 try{
   const page=await browser.newPage();
   page.setDefaultTimeout(120000);
   await page.goto('http://127.0.0.1:8792/');
   await page.waitForFunction(()=>ready);
   const stats=await page.evaluate(async()=>{
     const anchor=new Float32Array(256);anchor[0]=1;
     const same=anchor.slice();same[1]=.1;
     const other=new Float32Array(256);other[2]=1;
     profiles.push({name:'Test',id:'test'});personId='test';refreshSpeakers();
     const s={learn:true,anchor,refine:true,gaps:[],event:{type:'session',seconds:0,words:[],tempo:0,range:0}};
     const result={score:.96,clear:true,range:45,speakers:[same,same]};
     const cue={raw:'ꯃꯅꯤꯄꯨꯔ',start:0,end:4000};
     for(const bad of [{clear:false},{score:.2},{speakers:[same,other]},{speakers:[other,other]}])observe(s,{...result,...bad},cue);
     const rejected=s.event.seconds===0;
     observe(s,result,cue);
     const valid=s.event.seconds===4&&s.event.vector[1]>0;
     profiles=[];personId='local';refreshSpeakers();
     const audio=new Int16Array(22050);await rememberOutput(wav(audio));
     return {rejected,valid,hash:JSON.parse(localStorage.outputHashes).includes(await digest(wav(audio)))};
   });
   assert.deepEqual(stats,{rejected:true,valid:true,hash:true});
   await page.click('nav [data-tab=transcribe]');
   await page.check('#natural');
   await page.evaluate(()=>start(new File([wav(new Int16Array(22050))],'silent.wav',{type:'audio/wav'})));
   await page.waitForFunction(()=>!session);
   assert.match(await page.innerText('#progress'),/Recognized a local export/);
   assert.equal(await page.evaluate(()=>personal().events.length),0);
   console.log('Passed speaker, noise, confidence, local replay and silence checks');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
