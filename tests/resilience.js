const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--no-sandbox']});
 try{
  const page=await browser.newPage();
  page.setDefaultTimeout(120000);
  await page.goto('http://127.0.0.1:8792/');
  await page.waitForFunction(()=>ready);
  const result=await page.evaluate(async()=>{
   let resolveMic,stopped=0,starts=0;
   navigator.mediaDevices.getUserMedia=()=>new Promise(r=>resolveMic=r);
   window.MediaRecorder=class {start(){starts++}};
   tab('clone');$('consent').checked=true;
   const request=$('record').onclick();
   tab('home');
   resolveMic({getTracks:()=>[{stop(){stopped++}}]});
   await request;
   const released=recordRequest===null;
   tab('clone');
   navigator.mediaDevices.getUserMedia=async()=>({getTracks:()=>[{stop(){stopped++}}]});
   MediaRecorder.prototype.start=()=>{throw Error('Recorder start failed')};
   await $('record').onclick();
   const failedCleanly=recordRequest===null&&!$('create').disabled;
   window.Worker=class {constructor(){throw Error('Unavailable')}};
   await job({}).catch(()=>{});
   const recovered=!active&&!$('generate').disabled;
   await write('check','before');
   let aborted=false;
   try{await writeBatch([['check','after'],['bad',()=>{}]])}catch{aborted=true}
   const original=await read('check');
   await Promise.all([updateProjects({id:'a',name:'A'},new Int16Array(5)),
                      updateProjects({id:'b',name:'B'},new Int16Array(4))]);
   const saved=(await read('projects')).length;
   await updateProjects(projects[0],undefined,true);
   const deleted=(await read('b'))===undefined&&(await read('projects')).length===1;
   return {released,stopped,starts,failedCleanly,recovered,aborted,original,saved,deleted};
  });
  assert.deepEqual(result,{released:true,stopped:2,starts:0,failedCleanly:true,recovered:true,
    aborted:true,original:'before',saved:2,deleted:true});
  console.log('Delayed permission, recorder and worker failure, atomic rollback and concurrent saves passed.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
