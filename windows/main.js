'use strict';
const {app,BrowserWindow,session,protocol,net}=require('electron');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const origin='https://voice.local';
app.commandLine.appendSwitch('disable-background-networking');
app.whenReady().then(()=>{
  protocol.handle('https',async req=>{
    const url=new URL(req.url);
    if(url.origin!==origin||!/^\/[a-zA-Z0-9_-][a-zA-Z0-9._-]*$/.test(url.pathname))return new Response('',{status:403});
    let result;
    try{result=await net.fetch(pathToFileURL(path.join(__dirname,'web',url.pathname.slice(1))).href)}
    catch{return new Response('',{status:404})}
    if(!/\.(html|js|mjs)$/.test(url.pathname))return result;
    const headers=new Headers(result.headers);
    headers.set('Cross-Origin-Opener-Policy','same-origin');
    headers.set('Cross-Origin-Embedder-Policy','require-corp');
    return new Response(result.body,{headers,status:result.status});
  });
  const s=session.defaultSession;
  s.webRequest.onBeforeRequest({urls:['http://*/*','https://*/*','ws://*/*','wss://*/*']},(details,done)=>{
    done({cancel:new URL(details.url).origin!==origin});
  });
  s.setPermissionRequestHandler((wc,permission,answer,d)=>{
    answer(permission==='media'&&wc?.getURL().startsWith(origin+'/')&&d.mediaTypes?.length===1&&d.mediaTypes[0]==='audio');
  });
  s.setPermissionCheckHandler((wc,permission,requestingOrigin,d)=>permission==='media'&&requestingOrigin===origin&&d.mediaType==='audio');
  s.on('will-download',(e,item)=>{
    if(!item.getURL().startsWith('blob:'+origin+'/')||!(/\.(mp3|wav|txt|srt)$/i.test(item.getFilename())))e.preventDefault();
  });
  const win=new BrowserWindow({width:1200,height:930,minWidth:420,minHeight:600,backgroundColor:'#0c1119',
    webPreferences:{sandbox:true,nodeIntegration:false,contextIsolation:true}});
  win.removeMenu();
  win.webContents.setWindowOpenHandler(()=>({action:'deny'}));
  win.webContents.on('will-navigate',e=>e.preventDefault());
  win.loadURL(origin+'/index.html');
});
app.on('window-all-closed',()=>app.quit());
