const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--no-sandbox']});
 try{
  const page=await browser.newPage();
  page.setDefaultTimeout(240000);
  await page.goto('http://127.0.0.1:8793');
  await page.waitForFunction(()=>ready);
  assert.ok(await page.isChecked('#naturalRead'));
  await page.uncheck('#naturalRead');
  await page.selectOption('#voice','1');
  await page.fill('#text','খুরুমজরি। ঐ মণিপুরদা লৈ।');
  await page.click('#generate');
  await page.waitForFunction(()=>!active);
  assert.equal(await page.innerText('#message'),'');
  const [file]=await Promise.all([page.waitForEvent('download'),page.click('#wav')]);
  await file.saveAs('build/male-standard.wav');
  const fs=require('fs');
  assert.ok(!fs.readFileSync('build/male.wav').equals(fs.readFileSync('build/male-standard.wav')));
  console.log('Standard and natural settings produced distinct narration.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
