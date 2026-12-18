'use strict';
let people={},personId='local',documents=[],learned=learnState([]),ready=false;
let session=null,asr=null,rows=[],dirty=false,docOwner='local',view='mayek';
const personal=()=>people[personId];
const blank=name=>({name,events:[],paused:false});
const progress=t=>$('progress').textContent=t;
const encoder=new TextEncoder();
let pending=Promise.resolve();
function persist(){
  const data=encoder.encode(JSON.stringify({people,personId,documents}));
  pending=pending.catch(()=>{}).then(()=>encryptState(data));
  return pending;
}
async function encryptState(data){
  const iv=crypto.getRandomValues(new Uint8Array(12));
  const cipher=await crypto.subtle.encrypt({name:'AES-GCM',iv},key,data);
  await write('learning2',{iv,cipher});
}
async function openLearning(){
  const saved=await read('learning2');
  if(saved){
    const bytes=await crypto.subtle.decrypt({name:'AES-GCM',iv:saved.iv},key,saved.cipher);
    ({people,personId,documents}=JSON.parse(new TextDecoder().decode(bytes)));
  }else people.local=blank('Personal');
  ready=true;
}
async function forgetClone(id){
  delete people[id];if(personId===id)personId='local';await persist();
}
function refreshSpeakers(){
  if(!ready)return;
  for(const p of profiles){
    people[p.id]??=blank(p.name);people[p.id].name=p.name;
  }
  if(!personal())personId='local';
  $('person').replaceChildren(...Object.entries(people).map(([id,p])=>new Option(p.name,id)));
  $('person').value=personId;
  renderLearning();library();
}
function renderLearning(){
  const p=personal(),clone=profiles.some(v=>v.id===personId);
  learned=learnState(p.events);
  $('toggleLearn').textContent=p.paused?'Resume learning':'Pause learning';
  $('natural').disabled=p.paused;
  $('linkConsent').hidden=!clone;
  $('refine').disabled=p.paused||!$('natural').checked;
  $('restore').hidden=!clone;
  $('removePerson').hidden=clone||personId==='local';
  $('reading').disabled=p.paused;
  $('teach').disabled=p.paused||docOwner!==personId;
  $('metrics').replaceChildren();
  const stats=[['Learned words',learned.known.size],['Clear speech',stamp(learned.seconds*1000)],
    ['Reviewed phrases',learned.reviews],['Corrections',learned.fixes.size],['Reusable phrases',learned.substitutions.size],['Voice updates',learned.adaptations.length],
    ['Reviewed word error',learned.total?(learned.errors/learned.total*100).toFixed(1)+'%':'—']];
  for(const [label,value] of stats){
    const card=document.createElement('div'),n=document.createElement('b');
    n.textContent=value;card.append(n,label);$('metrics').append(card);
  }
  $('vocabulary').textContent=[...learned.known].join(' · ')||'No recurring words yet.';
  $('events').replaceChildren();
  for(const e of [...p.events].reverse()){
    const label=e.type==='session'?Math.round(e.seconds)+'s clear speech'+(e.vector?' · Voice refined':''):
      (e.type==='reading'?'Read ':'Reviewed ')+e.from+' → '+e.to;
    entry($('events'),label,{Undo:()=>modify(p.events.filter(x=>x!==e))});
  }
}
async function modify(events){
  const p=personal(),old=p.events;
  p.events=events;
  try{await persist()}catch(e){p.events=old;throw e}
  renderLearning();changed();
}
function changePerson(id){
  personId=id;$('natural').checked=$('refine').checked=false;
  refreshSpeakers();
  if(profiles.some(p=>p.id===id))$('voice').value=id;
  else if(profiles.some(p=>p.id===$('voice').value))$('voice').value='0';
  changed();return persist();
}
$('person').onchange=()=>changePerson($('person').value);
function askName(label,value=''){
  const dlg=$('nameDialog');
  $('question').textContent=label;$('answer').value=value;
  dlg.returnValue='';dlg.showModal();
  return new Promise(resolve=>{dlg.onclose=()=>resolve(dlg.returnValue==='ok'?$('answer').value.trim():'')});
}
$('newPerson').onclick=async()=>{
  const name=await askName('Name of speaker');
  if(name){const id=crypto.randomUUID();people[id]=blank(name);return changePerson(id)}
};
$('removePerson').onclick=()=>{
  if(confirm('Remove this speaker and learning history? Saved transcripts remain.')){
    delete people[personId];return changePerson('local');
  }
};
$('toggleLearn').onclick=async()=>{
  personal().paused=!personal().paused;
  $('natural').checked=$('refine').checked=false;renderLearning();await persist();
};
$('natural').onchange=()=>{$('refine').checked=false;$('refine').disabled=!$('natural').checked};
$('reading').onclick=async()=>{
  const from=$('written').value.trim(),to=$('spoken').value.trim();
  if(!from||!to||personal().paused)return;
  await modify([...personal().events,{type:'reading',from,to}]);$('written').value=$('spoken').value='';
};
$('restore').onclick=()=>{
  if(confirm('Remove all voice and pacing refinements?'))return modify(personal().events.map(e=>{
    const copy={...e};delete copy.vector;return copy;
  }));
};
$('reset').onclick=()=>{if(confirm('Delete all learned words, readings, corrections and voice changes for this speaker?'))return modify([])};
function canNavigate(name){
  if(!ready||active)return false;
  if(session){progress('Stop or cancel this session first.');return false}
  if(!['listen','transcribe'].includes(name)){releaseASR();$('natural').checked=$('refine').checked=false;$('refine').disabled=true}
  return true;
}
function releaseASR(){asr?.terminate();asr=null}
function library(){
  $('transcripts').textContent=documents.length?'':'No saved transcripts.';
  for(const d of documents){
    entry($('transcripts'),d.name,{Open:()=>{
      if(dirty&&!confirm('Replace unsaved transcript?'))return;
      rows=structuredClone(d.rows);docOwner=d.owner;dirty=false;
      $('docName').value=d.name;view=d.view;$('script').value=view;
      tab('transcribe');progress('Saved transcript');draw();renderLearning();
    },Delete:async()=>{
      if(!confirm('Delete this saved transcript?'))return;
      documents=documents.filter(x=>x!==d);await persist();library();
    }});
  }
}
function shownIn(c,script){
  if(script==='mayek')return c.shown;
  if(c.edits.mayek!==undefined)return adaptedScript(c.edits.mayek,script);
  return c.views?.[script]??renderScript(c.shown,script);
}
function cueText(c){return c.edits[view]??shownIn(c,view)}
function transcript(){return rows.map(cueText).join('\n')}
function line(c){
  const box=document.createElement('div'),top=document.createElement('div'),time=document.createElement('span');
  const area=document.createElement('textarea'),orig=document.createElement('small');
  box.className='cue';top.className='cueTop';time.textContent=stamp(c.start)+' – '+stamp(c.end);
  orig.textContent='Original · '+c.raw;top.append(time,orig);
  area.value=cueText(c);area.setAttribute('aria-label','Transcript '+time.textContent);
  area.oninput=()=>{c.edits[view]=area.value;dirty=true};
  box.append(top,area);
  if(c.uncertain){
    const flag=document.createElement('small');flag.textContent='Check this line · uncertain recognition';box.append(flag);
  }
  if(c.alternatives?.length){
    const details=document.createElement('details'),summary=document.createElement('summary');
    summary.textContent='Other readings';details.append(summary);
    for(const alt of new Set([c.raw,...c.alternatives])){
      const button=document.createElement('button');button.textContent=adaptedScript(alt,view);
      button.onclick=()=>{area.value=button.textContent;area.oninput();details.open=false};
      details.append(button);
    }
    box.append(details);
  }
  $('cues').append(box);
}
function draw(){
  $('editor').hidden=!rows.length;$('cues').replaceChildren();rows.forEach(line);
  $('teach').disabled=personal().paused||docOwner!==personId;
}
$('script').onchange=()=>{view=$('script').value;draw();progress('Edits are kept per script. Reviews teach the selected script.')};
$('saveText').onclick=async()=>{
  if(!rows.length)return;
  documents.unshift({name:$('docName').value||'Transcript',owner:docOwner,view,rows:structuredClone(rows)});
  try{await persist()}catch(e){documents.shift();throw e}
  dirty=false;library();progress('Saved in Library.');
};
$('teach').onclick=async()=>{
  if(personal().paused||docOwner!==personId||session)return;
  const events=rows.filter(c=>cueText(c).trim()&&c.reviewed?.[view]!==cueText(c).trim());
  if(!events.length)return progress('No new reviews.');
  if(!confirm('Confirm '+events.length+' reviewed lines for this speaker? Exact phrase corrections will be remembered.'))return;
  $('teach').disabled=true;
  try{
    await modify([...personal().events,...events.map(c=>({type:'review',from:renderScript(c.raw,view),phraseFrom:adaptedScript(c.raw,view),shown:shownIn(c,view),to:cueText(c).trim()}))]);
    for(const c of events){c.reviewed??={};c.reviewed[view]=cueText(c).trim()}
    progress('Review recorded. Undo individual changes in MayekLearn.');
  }finally{$('teach').disabled=personal().paused||docOwner!==personId}
};
$('toStudio').onclick=()=>{
  if($('text').value.trim()&&!confirm('Replace the current Studio text?'))return;
  $('text').value=transcript();$('title').value=$('docName').value;
  if(profiles.some(p=>p.id===personId))$('voice').value=personId;
  changed();tab('studio');
};
$('copyText').onclick=async()=>{
  try{await navigator.clipboard.writeText(transcript())}
  catch{
    const box=document.createElement('textarea');box.value=transcript();document.body.append(box);box.select();
    const ok=document.execCommand('copy');box.remove();if(!ok)return progress('Clipboard unavailable. Use Export TXT.');
  }
  progress('Copied.');
};
for(const ext of ['txt','srt'])$(ext==='txt'?'txtOut':'srt').onclick=()=>{
  const value=ext==='txt'?transcript():subtitle(rows.map(c=>({...c,text:cueText(c)})));
  return saveAudio(new Blob([value],{type:'text/plain;charset=utf-8'}),ext,$('docName').value);
};
// Remember local exports by hash, without retaining a second copy of the recording.
async function digest(blob){
  const bytes=blob instanceof ArrayBuffer?blob:await blob.arrayBuffer();
  const hash=await crypto.subtle.digest('SHA-256',bytes);
  return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('');
}
async function markRendered(pcm,blob){
  if(pcm.byteLength>64000000)return;
  await rememberOutput(blob??wav(pcm));
}
async function rememberOutput(blob){
  const id=await digest(blob);
  const hashes=safeJson(localStorage.outputHashes,[]);
  try{localStorage.outputHashes=JSON.stringify([...new Set([id,...hashes])].slice(0,200))}catch{}
}
function lock(on){
  for(const id of ['person','manage','upload','natural','refine','script','teach','saveText','toStudio','txtOut','srt','copyText'])$(id).disabled=on;
  $('abort').hidden=!on;
  document.querySelector('nav').inert=on;
  if(!on){
    $('dictate').textContent='● Start dictation';$('dictate').disabled=false;
    $('natural').checked=$('refine').checked=false;renderLearning();
  }
}
function shutdown(s){
  s.resumeImport?.();
  s.stream?.getTracks().forEach(t=>t.stop());
  s.node?.disconnect();s.ctx?.close().catch(()=>{});s.ctx=null;
}
function fail(s,msg){
  if(!s||session!==s)return;
  session=null;s.queue.length=0;shutdown(s);releaseASR();lock(false);progress(msg);
}
$('abort').onclick=()=>fail(session,'Cancelled. Completed text retained. No session learning saved.');
function observe(s,result,c){
  if(!s.learn||!result.clear||result.score<.75)return;
  const seconds=(c.end-c.start)/1000;
  const a=s.event;
  const v=result.speakers;
  if(v){
    if(cosine(v[0],v[1])<.62)return;
    if(!s.anchor)s.anchor=average(v[0],v[1],.5);
  }
  if(s.anchor){
    if(!v||v.some(x=>cosine(x,s.anchor)<.70))return;
    if(s.refine&&profiles.some(p=>p.id===personId)){
      const mean=average(v[0],v[1],.5);
      a.vector=Array.from(a.vector?average(a.vector,mean,seconds/(a.seconds+seconds)):mean);
    }
  }
  a.seconds+=seconds;
  if(result.score>=.85)a.words.push(...new Set(words(c.raw)));
  a.range+=result.range*seconds;
  a.tempo+=words(c.raw).length;
  if(s.last!=null)s.gaps.push(Math.min(1200,c.start-s.last+440));
  s.last=c.end;
}
async function finish(s){
  if(session!==s||!s.closed||s.queue.length||s.running||s.finishing)return;
  s.finishing=true;
  const a=s.event;
  $('abort').disabled=true;
  try{
    if(a.seconds){
      a.tempo/=a.seconds;a.range/=a.seconds;
      a.pause=s.gaps.length?s.gaps.reduce((x,y)=>x+y,0)/s.gaps.length:400;
      await modify([...personal().events,a]);
    }
    progress((rows.length?rows.length+(rows.length===1?' phrase':' phrases')+' transcribed.':'No clear speech detected.')+
      (a.seconds?' Learned from '+Math.round(a.seconds)+' seconds.':s.learn?' No audio passed learning checks.':' No automatic learning.')+
      (s.blocked?' Recognized a local export.':''));
  }catch(e){progress('Transcript retained. Learning could not be saved. '+e.message)}
  finally{session=null;lock(false);$('abort').disabled=false;releaseASR()}
}
function pump(s){
  if(session!==s||s.running)return;
  const c=s.queue.shift();
  s.resumeImport?.();
  if(!c){finish(s);return}
  s.running=true;
  progress('Transcribing · '+stamp(c.start)+' · '+s.queue.length+' waiting');
  try{asr??=new Worker('recognize.js')}catch(e){return fail(s,e.message)}
  asr.onerror=e=>fail(s,e.message||'Recognition unavailable. Update your browser runtime.');
  asr.onmessage=({data:d})=>{
    if(session!==s)return;
    if(d.error)return fail(s,d.error);
    if(d.status)return progress(d.status);
    if(d.raw){
      const row={start:c.start,end:c.end,raw:d.raw,shown:personalize(d.raw,d.choices,learned),edits:{}};
      row.uncertain=d.score<.8||!d.clear;
      row.alternatives=d.choices.filter(t=>t&&t!==row.shown).slice(0,3);
      row.views={};
      for(const script of ['bengali','latin']){
        const original=renderScript(row.raw,script);
        row.views[script]=learned.fixes.get(original)??personalize(adaptedScript(row.shown,script),d.choices.map(v=>adaptedScript(v,script)),learned);
      }
      observe(s,d,row);rows.push(row);dirty=true;$('editor').hidden=false;line(row);
      $('cues').scrollTop=$('cues').scrollHeight;
    }
    s.running=false;
    if(s.live&&!s.closed)progress('Listening · '+stamp(s.detector.pos));
    pump(s);
  };
  try{asr.postMessage({pcm:c.pcm,adapt:s.learn},[c.pcm.buffer])}catch(e){fail(s,e.message)}
}
function closeInput(s){
  if(session!==s||s.closed)return;
  shutdown(s);s.detector.flush();s.closed=true;$('dictate').disabled=true;
  progress('Finishing transcript…');pump(s);
}
function stopLive(){
  const s=session;
  if(!s?.live||s.closed||s.stopping)return;
  s.stopping=true;$('dictate').disabled=true;
  s.stream?.getTracks().forEach(t=>t.stop());
  s.node?.port.postMessage('flush');
  setTimeout(()=>closeInput(s),400);
}
// Limit the extra PCM held while the recognition worker catches up.
// Check capacity every 100 ms, less than the minimum 160 ms voiced phrase.
async function feedImport(s,audio){
  const channels=Array.from({length:audio.numberOfChannels},(_,i)=>audio.getChannelData(i));
  const pcm=channels[0];
  let offset=0,nextYield=160000;
  while(offset<pcm.length&&session===s){
    if(s.queue.length>=4){
      await new Promise(resolve=>{s.resumeImport=resolve});
      s.resumeImport=null;
      continue;
    }
    const end=Math.min(pcm.length,offset+1600);
    for(let k=1;k<channels.length;k++){
      const other=channels[k];
      for(let i=offset;i<end;i++)pcm[i]+=(other[i]-pcm[i])/(k+1);
    }
    s.detector.push(pcm.subarray(offset,end));
    offset=end;
    if(offset>=nextYield){
      nextYield=offset+160000;
      await new Promise(resolve=>setTimeout(resolve,0));
    }
  }
}
async function start(file){
  if(!ready||active||session||recordRequest||recorder?.state==='recording')return;
  if(dirty&&!confirm('Replace unsaved transcript?'))return;
  const s=session={live:!file,queue:[],learn:$('natural').checked&&!personal().paused,refine:$('refine').checked,
    event:{type:'session',seconds:0,words:[],tempo:0,range:0},gaps:[]};
  worker?.terminate();worker=null;$('play').pause();$('review').pause();
  rows=[];dirty=false;docOwner=personId;draw();lock(true);$('dictate').disabled=true;
  $('docName').value=file?.name||'Dictation '+new Date().toLocaleString();
  s.detector=new PhraseDetector(c=>{
    if(session!==s)return;
    s.queue.push(c);pump(s);
    if(s.live&&s.queue.length>=45)stopLive();
  });
  try{
    progress('Preparing audio…');
    const p=profiles.find(v=>v.id===personId);
    if(s.learn&&p)s.anchor=new Float32Array(await crypto.subtle.decrypt({name:'AES-GCM',iv:p.iv},key,p.cipher));
    if(session!==s)return;
    if(file){
      if(file.size>256*1024**2)throw Error('Use a file under 256 MB.');
      const bytes=await file.arrayBuffer();
      if(session!==s)return;
      if(s.learn&&safeJson(localStorage.outputHashes,[]).includes(await digest(bytes))){
        s.blocked=true;s.learn=false;s.anchor=null;
      }
      if(session!==s)return;
      const ctx=new OfflineAudioContext(1,1,16000);
      const audio=await ctx.decodeAudioData(bytes);
      if(session!==s)return;
      if(audio.duration>1800)throw Error('Split recordings longer than 30 minutes.');
      await feedImport(s,audio);
      closeInput(s);
    }else{
      const ctx=s.ctx=new AudioContext({sampleRate:16000});
      await ctx.resume();await ctx.audioWorklet.addModule('capture.js');
      if(session!==s||s.stopping||document.hidden)return fail(s,'Microphone stopped.');
      const input=s.stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}});
      if(session!==s||s.stopping||document.hidden){shutdown(s);fail(s,'Microphone stopped.');return}
      const node=s.node=new AudioWorkletNode(ctx,'capture',{channelCount:1,channelCountMode:'explicit'});
      node.port.onmessage=({data})=>{
        if(session!==s||s.closed)return;
        if(data===null)return closeInput(s);
        s.detector.push(data);
        if(s.detector.pos>=1800000)stopLive();
      };
      const firstTrack=input.getAudioTracks()[0];
      if(firstTrack)firstTrack.onended=stopLive;
      ctx.createMediaStreamSource(input).connect(node).connect(ctx.destination);
      $('dictate').disabled=false;$('dictate').textContent='■ Stop dictation';
      progress('Listening…');
    }
  }catch(e){fail(s,e.message||String(e))}
}
$('dictate').onclick=()=>session?stopLive():start();
$('upload').onchange=e=>{const f=e.target.files[0];e.target.value='';if(f)start(f)};
document.addEventListener('visibilitychange',()=>{
  if(document.hidden){stopLive();stopCloneRecording()}
});
init();
