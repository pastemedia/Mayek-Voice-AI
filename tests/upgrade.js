const {chromium}=require('playwright-core');
const assert=require('node:assert/strict');
(async()=>{
 const b=await chromium.launch({executablePath:'/usr/bin/chromium',args:['--no-sandbox']});
 try{
 const p=await b.newPage();p.setDefaultTimeout(180000);
 await p.goto('http://127.0.0.1:8792/');
 await p.waitForFunction(()=>ready);
 // Seed the v0.1 stores without v0.2 learning records, then reload.
 await p.evaluate(async()=>{
   const iv=crypto.getRandomValues(new Uint8Array(12));
   const cipher=await crypto.subtle.encrypt({name:'AES-GCM',iv},key,new Float32Array(256).fill(.02));
   await write('profiles',[{id:'old',name:'Old voice',base:1,iv,cipher}]);
   await write('projects',[{id:'test',name:'Saved',voice:'old',opts:options(),text:'ꯑꯃ'}]);
   await write('test',new Int16Array(22050));localStorage.dict=JSON.stringify({'abc':'ꯑꯃ'});
 });
 await p.reload();await p.waitForFunction(()=>ready);
 await p.click('nav [data-tab=library]');await p.click('#projects button');
 await p.waitForSelector('#player');
 assert.ok(await p.evaluate(async()=>dict.abc==='ꯑꯃ'&&$('voice').value==='old'&&
   (await crypto.subtle.decrypt({name:'AES-GCM',iv:profiles[0].iv},key,profiles[0].cipher)).byteLength===1024));
 await p.selectOption('#person','old');
 await p.click('nav [data-tab=learn]');
 await p.fill('#written','abc');await p.fill('#spoken','ꯑꯅꯤ');await p.click('#reading');
 await p.waitForFunction(()=>learned.pronounce.abc==='ꯑꯅꯤ');
 await p.reload();await p.waitForFunction(()=>ready);
 assert.ok(await p.evaluate(()=>personId==='old'&&learned.pronounce.abc==='ꯑꯅꯤ'));
 await p.selectOption('#person','local');assert.ok(await p.evaluate(()=>!learned.pronounce.abc));
 console.log('Upgrade and per-speaker pronunciation checks passed.');
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
