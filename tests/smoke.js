const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
const fs=require('node:fs');
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/chromium',args:['--no-sandbox']});
 try{
 const page=await browser.newPage({viewport:{width:390,height:850}});
 page.on('console',m=>console.log(m.text().slice(0,300)));
 page.on('pageerror',e=>console.error(e));
 await page.goto('http://127.0.0.1:8792');
 await page.waitForSelector('#voice option',{state:'attached'});
 await page.click('#sample');
 console.log(await page.textContent('#normalized'));
 await page.screenshot({path:'/tmp/studio.png'});
 async function finish(){
  await page.waitForFunction(()=>!active,null,{timeout:240000});
  assert.equal(await page.innerText('#message'),'');
 }
 async function synth(name){
  await page.click('#generate');await finish();
  console.log(name,await page.evaluate(()=>[track.length/22050,track.reduce((a,b)=>a+Math.abs(b),0)/track.length]));
  const [d]=await Promise.all([page.waitForEvent('download'),page.click('#wav')]);
  await d.saveAs('build/'+name+'.wav');
 }
 await synth('female');
 await page.click('#save');await page.waitForFunction(()=>projects.length===1);
 await page.reload();await page.click('nav [data-tab=library]');await page.click('#projects button');
 await page.waitForSelector('#player');await page.selectOption('#voice','1');
 await page.fill('#text','খুরুমজরি। ঐ মণিপুরদা লৈ।');await synth('male');
 const [mp3]=await Promise.all([page.waitForEvent('download'),page.click('#mp3')]);
 await mp3.saveAs('build/sample.mp3');
 await page.click('nav [data-tab=clone]');
 await page.check('#consent');
 await page.fill('#name','Test profile');
 const wav=fs.readFileSync('build/male.wav'),pcm=wav.subarray(44);
 const test=Buffer.concat([wav.subarray(0,44),...Array(Math.ceil(35*44100/pcm.length)).fill(pcm)]);
 test.writeUInt32LE(test.length-8,4);test.writeUInt32LE(test.length-44,40);
 await page.setInputFiles('#audio',{name:'test.wav',mimeType:'audio/wav',buffer:test});
 await page.click('#create');await page.waitForFunction(()=>profiles.length||(!active&&$('message').textContent),null,{timeout:120000});
 console.log(await page.innerText('#message'));
 assert.equal(await page.evaluate(()=>profiles.length),1);
 await page.fill('#text','khurumjari. ei manipurda lei.');
 await synth('converted');
 console.log('PASS');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
