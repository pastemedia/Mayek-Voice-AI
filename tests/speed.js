const {chromium}=require('playwright-core'),assert=require('assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--no-sandbox']});
 try{
  const p=await browser.newPage();
  p.setDefaultTimeout(240000);
  await p.goto('http://127.0.0.1:'+process.argv[2]);
  await p.waitForFunction(()=>ready);
  await p.click('[data-tab=studio]');
  console.log('isolated',await p.evaluate(()=>crossOriginIsolated));
  for(const text of ['খুরুমজরি।','ঐ মণিপুরদা লৈ।','ঐ মণিপুরদা লৈ।']){
   await p.fill('#text',text);
   const t=Date.now();
   await p.click('#generate');await p.waitForFunction(()=>!active);
   assert.equal(await p.innerText('#message'),'');
   const info=await p.evaluate(async()=>[track.length,await digest(wav(track))]);
   console.log(text,Date.now()-t,info);
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
