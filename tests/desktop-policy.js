// Exercise Electron permission and request handlers without making a network connection.
const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
let request,check,filter;
const session={defaultSession:{
 setPermissionRequestHandler:fn=>request=fn,
 setPermissionCheckHandler:fn=>check=fn,
 webRequest:{onBeforeRequest:(_,fn)=>filter=fn},
 on(){}
}};
const electron={app:{commandLine:{appendSwitch(){}},whenReady:()=>({then:fn=>fn()}),on(){}},
 protocol:{handle(){}},session,BrowserWindow:class{
   webContents={setWindowOpenHandler(){},on(){}};
   removeMenu(){} loadURL(){}
 }};
vm.runInNewContext(fs.readFileSync('windows/main.js','utf8'),{
 URL,require:name=>name==='electron'?electron:require(name)
});
const origin='https://voice.local';
for(const url of [origin+'/index.html','https://voice.local.example/test','http://voice.local/test',
                  'ws://example.invalid','wss://example.invalid','https://example.invalid']){
 let denied;
 filter({url},r=>{denied=r.cancel});
 assert.equal(denied,!url.startsWith(origin+'/'));
}
for(const mediaTypes of [['audio'],['video'],['audio','video'],[],undefined]){
 for(const url of [origin,'https://example.invalid']){
  let allowed;
  request({getURL:()=>url+'/index.html'},'media',v=>{allowed=v},{mediaTypes});
  assert.equal(allowed,url===origin&&mediaTypes?.length===1&&mediaTypes[0]==='audio');
 }
}
assert.equal(check(null,'media',origin,{mediaType:'audio'}),true);
assert.equal(check(null,'media',origin,{mediaType:'video'}),false);
assert.equal(check(null,'media','https://example.invalid',{mediaType:'audio'}),false);
console.log('Electron origin and microphone policy checks passed.');
