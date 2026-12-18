'use strict';
const $=id=>document.getElementById(id), statusMsg=s=>$('message').textContent=s;
const demo='ꯈꯨꯔꯨꯝꯖꯔꯤ꯫ ꯑꯩ ꯃꯅꯤꯄꯨꯔꯗꯥ ꯂꯩ꯫';
let db,key,worker,track,trackName,clip,recorder,active=false;
function safeJson(raw,fallback){try{const v=JSON.parse(raw);return v&&typeof v==='object'&&Array.isArray(v)===Array.isArray(fallback)?v:fallback}catch{return fallback}}
let profiles=[],projects=[],dict=safeJson(localStorage.dict,{});
const settings={speed:['Speed',.65,1.45,.05,1],pitch:['Pitch',.8,1.2,.05,1],volume:['Volume',.1,1.2,.05,.9],pause:['Pause (ms)',0,1200,50,300]};
function tab(name){
  if(!canNavigate(name))return;
  if(name!=='clone')stopCloneRecording();
  $('desk').hidden=!['listen','transcribe'].includes(name);
  for(const section of document.querySelectorAll('section'))section.hidden=section.id!==name;
  for(const el of document.querySelectorAll('nav button'))el.classList.toggle('active',el.dataset.tab===name);
  window.scrollTo(0,0);
}
for(const b of document.querySelectorAll('[data-tab]'))b.onclick=()=>tab(b.dataset.tab);
for(const [id,[label,min,max,step,val]] of Object.entries(settings)){
  const l=document.createElement('label');
  l.innerHTML=label+' <output></output><input type="range" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+val+'">';
  $('sliders').append(l);
  $(id).oninput=()=>l.querySelector('output').value=$(id).value;
  $(id).oninput();
}
function read(id){
  return new Promise((resolve,reject)=>{
    const r=db.transaction('local').objectStore('local').get(id);
    r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);
  });
}
function write(id,value){return writeBatch([[id,value]])}
function writeBatch(entries){
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('local','readwrite'),s=tx.objectStore('local');
    try{
      for(const [id,value] of entries){
        if(value===undefined)s.delete(id);else s.put(value,id);
      }
    }catch(e){tx.abort();reject(e);return}
    tx.oncomplete=resolve;tx.onabort=()=>reject(tx.error);
  });
}
function entry(root,name,buttons){
  const row=document.createElement('div'),b=document.createElement('b');
  row.className='entry';b.textContent=name;row.append(b);
  for(const [title,fn] of Object.entries(buttons)){
    const btn=document.createElement('button');btn.textContent=title;btn.onclick=fn;row.append(btn);
  }
  root.append(row);
}
function refresh(){
  refreshSpeakers();
  const selected=$('voice').value;
  $('profiles').replaceChildren();$('voice').replaceChildren();
  for(const p of [{id:'0',name:'Female'},{id:'1',name:'Male'},...profiles]){
    $('voice').add(new Option(p.name,p.id));
    const actions={'Use voice':async()=>{if(p.iv)await changePerson(p.id);$('voice').value=p.id;changed();tab('studio')}};
    if(p.iv){
      actions.Rename=async()=>{
        const name=await askName('Voice name',p.name);
        if(name){p.name=name.slice(0,48);await write('profiles',profiles);refresh()}
      };
      actions.Delete=async()=>{
        if(!confirm('Delete this voice profile? Saved audio will remain.'))return;
        await forgetClone(p.id);profiles=profiles.filter(x=>x!==p);await write('profiles',profiles);refresh();
      };
    }
    entry($('profiles'),p.name,actions);
  }
  if([...$('voice').options].some(o=>o.value===selected))$('voice').value=selected;
  for(const id of ['projects','recent']){
    $(id).textContent=projects.length?'':'No saved narrations yet.';
    for(const p of projects.slice(0,id==='recent'?3:projects.length)){
      entry($(id),p.name,{Open:async()=>{
        $('title').value=p.name;$('text').value=p.text;$('voice').value=p.voice;
        $('naturalRead').checked=p.natural??false;
        for(const [id,value] of Object.entries(p.opts)){$(id).value=value;$(id).oninput()}
        changed();tab('studio');
        if(!$('voice').value)statusMsg('Select another voice. This profile was deleted.');
        const audio=await read(p.id);if(audio)show(audio,p.name);
      },Delete:async()=>{
        if(!confirm('Delete this saved project and audio?'))return;
        await updateProjects(p,undefined,true);
      }});
    }
  }
}
function changed(){
  $('normalized').textContent=prepare($('text').value,{...dict,...learned.pronounce});
  $('count').textContent=$('text').value.length+' characters';
  $('play').pause();
  URL.revokeObjectURL($('play').src);
  $('play').removeAttribute('src');
  $('player').hidden=true;track=null;
}
function rules(){
  $('rules').replaceChildren();
  for(const [k,v] of Object.entries(dict))entry($('rules'),k+' → '+v,{Remove:()=>{delete dict[k];rules()}});
  localStorage.dict=JSON.stringify(dict);changed();
}
$('add').onclick=()=>{
  const a=$('word').value.trim(),b=$('say').value.trim();
  if(a&&b){dict={...dict,[a]:b};$('word').value=$('say').value='';rules()}
};
$('sample').onclick=()=>{$('text').value=demo;changed()};
$('new').onclick=()=>{$('title').value='Untitled narration';$('text').value='';changed();tab('studio')};
$('text').oninput=changed;
$('naturalRead').onchange=changed;
$('txt').onchange=async e=>{const f=e.target.files[0];if(f){$('text').value=await f.text();$('title').value=f.name;changed()}};
$('voice').onchange=()=>{
  if(profiles.some(p=>p.id===$('voice').value))return changePerson($('voice').value);
  changed();
};
for(const id of Object.keys(settings))$(id).addEventListener('input',changed);
function options(){return Object.fromEntries(Object.keys(settings).map(k=>[k,+$(k).value]))}
let projectWrites=Promise.resolve();
function updateProjects(p,audio,remove=false){
  const commit=async()=>{
    const next=remove?projects.filter(x=>x!==p):[p,...projects];
    await writeBatch([['projects',next],[p.id,audio]]);
    projects=next;refresh();
  };
  const result=projectWrites.then(commit);
  projectWrites=result.catch(()=>{});
  return result;
}
$('save').onclick=async()=>{
  if(!$('text').value.trim()||active)return statusMsg('Finish editing before saving.');
  const p={id:crypto.randomUUID(),name:$('title').value.trim()||'Narration',voice:$('voice').value,opts:options(),natural:$('naturalRead').checked,text:$('text').value};
  await updateProjects(p,track??undefined);statusMsg('Saved to Library.');
};
function busy(on){
  active=on;
  for(const id of ['generate','create','mp3','save','record','audio','txt','text','voice','sample','new',...Object.keys(settings)])$(id).disabled=on;
  for(const node of document.querySelectorAll('nav,section'))node.inert=on;
  $('cancel').hidden=!on;$('person').disabled=on;$('manage').disabled=on;
}
function job(data,chunk,transfer){
  return new Promise((resolve,reject)=>{
    if(active)return reject(Error('A job is already running.'));
    releaseASR();busy(true);statusMsg('Preparing audio…');
    function stop(reason){worker?.terminate();worker=null;busy(false);reject(Error(reason))}
    try{worker??=new Worker('speech.js')}catch(e){return stop(e.message)}
    $('cancel').onclick=()=>stop('Cancelled.');
    worker.onerror=e=>stop(e.message||'Speech worker failed.');
    worker.onmessage=({data:r})=>{
      if(r.error)return stop(r.error);
      if(r.status)return statusMsg(r.status);
      if(r.chunk)return chunk(r.chunk);
      busy(false);statusMsg('');resolve(r);
    };
    try{worker.postMessage(data,transfer||[])}catch(e){stop(e.message)}
  });
}
function pauseBuffer(samples,natural){
  const buf=new Int16Array(samples);
  if(!natural||samples<64)return buf;
  let s=0x9e3779b9,lp=0;
  const fade=Math.min(220,samples>>2);
  for(let i=0;i<samples;i++){
    s=(Math.imul(s,1664525)+1013904223)>>>0;
    const white=(s/2147483648)-1;
    lp=lp*.82+white*.18;
    const env=i<fade?i/fade:i>=samples-fade?(samples-1-i)/fade:1;
    buf[i]=Math.round(lp*14*env);
  }
  return buf;
}
$('generate').onclick=async()=>{
  const lines=segments(prepare($('text').value,{...dict,...learned.pronounce})),voice=$('voice').value,opts=options();
  if(!lines.length||!voice)return statusMsg('Enter text and select a voice.');
  const p=profiles.find(x=>x.id===voice);
  const target=p?new Float32Array(await crypto.subtle.decrypt({name:'AES-GCM',iv:p.iv},key,p.cipher)):null;
  if(target&&personId===p.id)target.set(adaptVoice(target,opts,learned.adaptations));
  $('play').pause();
  $('player').hidden=true;
  opts.natural=$('naturalRead').checked;opts.speaker=p?p.base:+voice;
  const chunks=[];let index=0;
  let length=0;
  await job({...opts,lines,target},x=>{
    if(index){
      const pause=pauseBuffer(Math.round(22.05*pauseMs(lines[index-1],opts)),opts.natural);
      chunks.push(pause);length+=pause.length;
    }
    index++;
    chunks.push(x);length+=x.length;
  });
  const pcm=new Int16Array(length);
  let offset=0;
  for(const c of chunks){pcm.set(c,offset);offset+=c.length}
  show(pcm,$('title').value||'Narration');$('player').scrollIntoView({block:'nearest'});
};
function wav(pcm){
  const h=new DataView(new ArrayBuffer(44));
  for(const [i,s] of [[0,'RIFF'],[8,'WAVEfmt '],[36,'data']])
    [...s].forEach((c,j)=>h.setUint8(i+j,c.charCodeAt(0)));
  for(const [i,v] of [[4,36+pcm.byteLength],[16,16],[24,22050],[28,44100],[40,pcm.byteLength]])h.setUint32(i,v,true);
  for(const [i,v] of [[20,1],[22,1],[32,2],[34,16]])h.setUint16(i,v,true);
  return new Blob([h,pcm],{type:'audio/wav'});
}
function show(pcm,name){
  const blob=wav(pcm);
  markRendered(pcm,blob);track=pcm;trackName=name;$('track').textContent=name;$('player').hidden=false;
  URL.revokeObjectURL($('play').src);$('play').src=URL.createObjectURL(blob);
  const ctx=document.querySelector('canvas').getContext('2d');
  ctx.clearRect(0,0,1200,90);ctx.fillStyle='#acffd9';
  const len=pcm.length;
  for(let i=0;i<1200;i+=4){
    const start=Math.floor(i*len/1200),end=Math.min(len,Math.ceil((i+4)*len/1200));
    let peak=730;
    for(let j=start;j<end;j++){const v=pcm[j],a=v<0?-v:v;if(a>peak)peak=a}
    const height=peak/730;
    ctx.fillRect(i,45-height,2,2*height);
  }
}
function toBase64(bytes){
  let s='';
  for(let i=0;i<bytes.length;i+=8192)s+=String.fromCharCode(...bytes.subarray(i,i+8192));
  return btoa(s);
}
async function saveAudio(blob,ext,title=trackName){
  if(ext==="mp3"||ext==="wav")await rememberOutput(blob);
  const name=title.replace(/[^\p{L}\p{N} _-]/gu,'').slice(0,70)||'Narration';
  if(window.MayekFiles){
    MayekFiles.begin(ext);
    try{
      for(let i=0;i<blob.size;i+=32768){
        const b=new Uint8Array(await blob.slice(i,i+32768).arrayBuffer());
        MayekFiles.append(toBase64(b));
      }
      MayekFiles.finish(name);
    }catch(e){MayekFiles.abort();throw e}
  }else{
    const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=name+'.'+ext;
    link.click();setTimeout(()=>URL.revokeObjectURL(link.href),60000);
  }
}
$('wav').onclick=()=>saveAudio(wav(track),'wav');
$('mp3').onclick=async()=>saveAudio((await job({samples:track})).mp3,'mp3');
function review(blob){
  clip=blob;URL.revokeObjectURL($('review').src);
  $('review').hidden=!blob;
  if(blob)$('review').src=URL.createObjectURL(blob);else $('review').removeAttribute('src');
}
$('audio').onchange=e=>{review(e.target.files[0]);e.target.value=''};
let recordRequest=null;
function stopCloneRecording(){
  if(recordRequest)recordRequest.cancelled=true;
  if(recorder?.state==='recording')recorder.stop();
}
$('consent').onchange=()=>{if(!$('consent').checked)stopCloneRecording()};
$('record').onclick=async()=>{
  if(recordRequest)return stopCloneRecording();
  if(!$('consent').checked)return statusMsg('Confirm permission first.');
  if(!window.MediaRecorder||!navigator.mediaDevices?.getUserMedia)return statusMsg('Use Import audio or update your system WebView.');
  const request=recordRequest={cancelled:false};
  const parts=[];
  let stream,timer;
  function release(){
    clearInterval(timer);
    stream?.getTracks().forEach(t=>t.stop());
    if(recordRequest!==request)return;
    recorder=null;recordRequest=null;
    $('record').textContent='● Record';$('audio').disabled=$('create').disabled=active;
  }
  $('record').textContent='Cancel';$('audio').disabled=$('create').disabled=true;
  try{
    stream=await navigator.mediaDevices.getUserMedia({audio:true});
    if(request.cancelled||document.hidden||$('clone').hidden||!$('consent').checked)return release();
    const capture=recorder=new MediaRecorder(stream);
    capture.ondataavailable=e=>parts.push(e.data);
    capture.onerror=()=>{request.failed=true;release();statusMsg('Recording failed. Try again.')};
    capture.onstop=()=>{
      if(!request.failed&&$('consent').checked&&parts.length)review(new Blob(parts,{type:capture.mimeType}));
      release();
    };
    capture.start();$('record').textContent='Stop';
    const started=performance.now();
    timer=setInterval(()=>{
      const seconds=Math.floor((performance.now()-started)/1000);
      $('record').textContent='Stop · '+seconds+'s';
      if(seconds>=60&&capture.state==='recording')capture.stop();
    },1000);
  }catch(e){release();if(!request.cancelled)statusMsg(e.message)}
};
$('create').onclick=async()=>{
  const name=$('name').value.trim();
  if(!name||!clip||!$('consent').checked)return statusMsg('Enter a name, add speech and confirm permission.');
  if(recorder?.state==='recording')return statusMsg('Stop recording first.');
  if(clip.size>50000000)return statusMsg('Choose a shorter clip under 50 MB.');
  const ctx=new OfflineAudioContext(1,1,22050),audio=await ctx.decodeAudioData(await clip.arrayBuffer());
  const pcm=new Float32Array(audio.getChannelData(0));
  for(let k=1;k<audio.numberOfChannels;k++){
    const other=audio.getChannelData(k);
    for(let i=0;i<pcm.length;i++)pcm[i]+=(other[i]-pcm[i])/(k+1);
  }
  const {embedding}=await job({pcm},null,[pcm.buffer]);
  if(!$('consent').checked)return statusMsg('Voice profile discarded.');
  const iv=crypto.getRandomValues(new Uint8Array(12));
  const cipher=await crypto.subtle.encrypt({name:'AES-GCM',iv},key,embedding);
  const p={name,iv,cipher,base:+$('base').value,id:crypto.randomUUID()};
  await write('profiles',[...profiles,p]);profiles.push(p);
  review(null);$('consent').checked=false;$('name').value='';
  refresh();await changePerson(p.id);$('voice').value=p.id;changed();tab('studio');statusMsg('Voice selected. Generate a sample to preview it.');
};
window.addEventListener('unhandledrejection',e=>statusMsg(e.reason?.message||String(e.reason||'Unexpected error')));
async function init(){
  const request=indexedDB.open('mayek-voice',1);
  request.onupgradeneeded=()=>request.result.createObjectStore('local');
  db=await new Promise((resolve,reject)=>{request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error)});
  key=await read('key');
  if(!key){key=await crypto.subtle.generateKey({name:'AES-GCM',length:256},false,['encrypt','decrypt']);await write('key',key)}
  projects=await read('projects')||[];profiles=await read('profiles')||[];
  await openLearning();rules();refresh();
}
