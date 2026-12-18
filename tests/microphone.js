const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--no-sandbox','--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream','--use-file-for-fake-audio-capture='+process.cwd()+'/build/male.wav']});
 try{
 const p=await b.newPage({viewport:{width:375,height:800}});
 await p.goto('http://127.0.0.1:8792');
 await p.click('nav [data-tab=clone]');
 await p.click('#record');
 assert.match(await p.innerText('#message'),/permission/);
 await p.check('#consent');await p.fill('#name','Artificial test speaker');await p.click('#record');
 await p.waitForFunction(()=>recorder?.state==='recording');
 await p.waitForTimeout(45000);await p.click('#record');
 await p.waitForFunction(()=>!!clip);
 console.log('Recorded bytes',await p.evaluate(async()=>[clip.size,(await new OfflineAudioContext(1,1,22050).decodeAudioData(await clip.arrayBuffer())).duration]));
 await p.click('#create');
 await p.waitForFunction(()=>profiles.length||(!active&&$('message').textContent&&!$('message').textContent.includes('permission')),null,{timeout:90000});
 console.log(await p.innerText('#message'));
 assert.equal(await p.evaluate(()=>profiles.length),1);
 await p.reload();await p.waitForFunction(()=>profiles.length===1);
 assert.ok(await p.evaluate(async()=>!key.extractable&&(await crypto.subtle.decrypt({name:'AES-GCM',iv:profiles[0].iv},key,profiles[0].cipher)).byteLength===1024));
 await p.click('nav [data-tab=voices]');
 p.on('dialog',d=>d.accept());await p.getByText('Delete',{exact:true}).click();
 await p.waitForFunction(()=>profiles.length===0);await p.reload();await p.waitForSelector('#voice option',{state:'attached'});
 assert.equal(await p.evaluate(()=>profiles.length),0);console.log('PASS');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
