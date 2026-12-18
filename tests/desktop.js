const {_electron}=require('playwright-core');
(async()=>{
 const app=await _electron.launch({executablePath:process.env.ELECTRON,args:['--no-sandbox','--disable-gpu','--user-data-dir=/tmp/mayek-test','build/windows/resources/app']});
 try{
 const p=await app.firstWindow();
 p.on('pageerror',e=>console.log(e));p.on('console',m=>console.log(m.text().slice(0,220)));
 await p.waitForSelector('#voice option',{state:'attached',timeout:90000});
 console.log("Shared memory available",await p.evaluate(()=>crossOriginIsolated));
 p.setDefaultTimeout(180000);
 await p.click('nav [data-tab=transcribe]');
 await p.setInputFiles('#upload','build/example0-0.wav');
 await p.waitForFunction(()=>!session);
 console.log(await p.innerText('#progress'));
 if(!await p.evaluate(()=>rows.length))throw Error('No transcript');
 await p.click('#toStudio');
 await p.click('#sample');await p.click('#generate');
 await p.waitForFunction(()=>!active,null,{timeout:180000});
 console.log(await p.evaluate(()=>[$('message').textContent,track?.length]));
 if(!await p.evaluate(()=>track?.length))throw Error('No audio');
 }finally{await app.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
