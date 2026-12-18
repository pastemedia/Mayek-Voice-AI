const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
const fs=require('node:fs');
(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--no-sandbox','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--use-file-for-fake-audio-capture='+process.cwd()+'/build/example0-1.wav']});
 try{
 const p=await b.newPage({viewport:{width:390,height:844}});
 p.on('pageerror',console.error);p.on('console',m=>console.log(m.text().slice(0,200)));
 p.on('dialog',d=>d.accept('Test speaker'));p.setDefaultTimeout(90000);
 await p.goto('http://127.0.0.1:8792/');
 await p.waitForFunction(()=>ready);
 await p.click('nav [data-tab=transcribe]');await p.check('#natural');
 await p.setInputFiles('#upload','build/example0-1.wav');
 await p.waitForFunction(()=>!session);
 console.log(await p.innerText('#progress'));
 console.log(await p.evaluate(()=>rows));
 assert.ok(await p.evaluate(()=>rows.length&&learned.seconds>0));
 await p.screenshot({path:'build/dictation.png',fullPage:true});
 await p.fill('.cue textarea >> nth=0','ꯑꯩ ꯃꯅꯤꯄꯨꯔ');
 await p.click('#teach');await p.waitForFunction(()=>learned.fixes.size>0);
 await p.click('#saveText');await p.waitForFunction(()=>!dirty);
 for(const id of ['srt','txtOut']){
 const [download]=await Promise.all([p.waitForEvent('download'),p.click('#'+id)]);
 const text=fs.readFileSync(await download.path(),'utf8');assert.ok(text.includes('ꯃꯅꯤꯄꯨꯔ'));
 if(id==='srt')assert.match(text,/00:00:00,\d+ --> /);
 }
 await p.reload();await p.waitForFunction(()=>ready);
 assert.ok(await p.evaluate(async()=>!!(await read('learning2')).cipher&&personalize(rows[0]?.raw||documents[0].rows[0].raw,[],learned)==='ꯑꯩ ꯃꯅꯤꯄꯨꯔ'));
 await p.click('nav [data-tab=library]');await p.click('#transcripts button');
 await p.selectOption('#script','latin');assert.match(await p.locator('.cue textarea').first().inputValue(),/manipur/);
 await p.selectOption('#script','bengali');assert.match(await p.locator('.cue textarea').first().inputValue(),/মণিপুর/);
 await p.click('#toStudio');assert.match(await p.inputValue('#text'),/মণিপুর/);
 await p.click('nav [data-tab=learn]');await p.click('#events button >> nth=0');
 await p.waitForFunction(()=>!learned.fixes.size);
 await p.click('#newPerson');await p.fill('#answer','Test speaker');await p.click('#nameDialog .primary');await p.waitForFunction(()=>personId!=='local');assert.equal(await p.evaluate(()=>learned.seconds),0);
 await p.click('#toggleLearn');await p.click('nav [data-tab=listen]');await p.click('#dictate');
 await p.waitForFunction(()=>session?.node||!session);console.log(await p.innerText('#progress'));
 await p.waitForFunction(()=>rows.length>0||!session);
 assert.ok(await p.evaluate(()=>session?.live&&rows.length));
 await p.click('#dictate');await p.waitForFunction(()=>!session);
 console.log(await p.innerText('#progress'));assert.equal(await p.evaluate(()=>learned.seconds),0);
 console.log('PASS');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
