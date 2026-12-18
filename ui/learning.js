'use strict';
let ML_CONS;
const ML_SIGNS={'ꯣ':'o','ꯤ':'i','ꯥ':'aa','ꯦ':'e','ꯧ':'ou','ꯨ':'u','ꯩ':'ei','꯭':''};
const ML_FINALS={'ꯛ':'k','ꯜ':'l','ꯝ':'m','ꯞ':'p','ꯟ':'n','ꯠ':'t','ꯡ':'ng','ꯢ':'i','ꯏ':'i','ꯎ':'u','ꯪ':'ng','꯫':'.','꯬':'.'};
function mayekLatin(text){
  if(!ML_CONS){
    ML_CONS=Object.fromEntries(L_CONS.map(([s,c])=>[c,s]));
    Object.assign(ML_CONS,{'ꯆ':'ch','ꯁ':'s','ꯖ':'j','ꯐ':'ph','ꯚ':'bh','ꯉ':'ng','ꯑ':''});
  }
  let s='';
  for(let i=0;i<text.length;i++){
    const c=text[i],n=text[i+1];
    if(c in ML_CONS)s+=ML_CONS[c]+(n in ML_SIGNS?ML_SIGNS[text[++i]]:c==='ꯔ'&&!/[ꯀ-꯭]/.test(n||'')?'':'a');
    else if(c>='꯰'&&c<='꯹')s+=c.charCodeAt(0)-0xabf0;
    else s+=ML_FINALS[c]??ML_SIGNS[c]??c;
  }
  return s;
}
function renderScript(s,script){
  return script==='latin'?mayekLatin(s):script==='bengali'?s.replace(/[ꯀ-ꯪ꯭]+/g,w=>{
    // Open final consonants represent a vowel, unlike lonsum (closed codas).
    const last=w.at(-1);
    return mayekToBengali(w)+(M_BASE[last]&&!['ꯑ','ꯎ','ꯏ'].includes(last)&&!M_LEX[w]?'া':'');
  }):s;
}
function stamp(ms,srt=false){
  const total=Math.max(0,Math.round(Number.isFinite(ms)?ms:0));
  const h=String(Math.floor(total/3600000)).padStart(2,'0');
  const m=String(Math.floor(total/60000)%60).padStart(2,'0');
  const s=String(Math.floor(total/1000)%60).padStart(2,'0');
  return srt?h+':'+m+':'+s+','+String(total%1000).padStart(3,'0'):h+':'+m+':'+s;
}
function subtitle(cues){
  return cues.filter(c=>c.text.trim()).map((c,i)=>[i+1,stamp(c.start,true)+' --> '+stamp(c.end,true),c.text.trim().replace(/\n+/g,' ')].join('\n')).join('\n\n')+'\n';
}
function words(s){return s.trim().split(/\s+/).filter(Boolean)}
function distance(a,b){
  let d=Array.from({length:b.length+1},(_,i)=>i);
  for(let i=0;i<a.length;i++){
    const next=[i+1];
    for(let j=0;j<b.length;j++)next.push(Math.min(next[j]+1,d[j+1]+1,d[j]+Number(a[i]!==b[j])));
    d=next;
  }
  return d[b.length];
}
function cosine(a,b){
  let x=0,y=0,z=0;
  for(let i=0;i<a.length;i++){x+=a[i]*b[i];y+=a[i]**2;z+=b[i]**2}
  return x/Math.sqrt(y*z||1);
}
function average(a,b,weight){return a.map((v,i)=>v*(1-weight)+b[i]*weight)}
function learnState(events){
  const s={substitutions:new Map(),counts:new Map(),fixes:new Map(),pronounce:{},seconds:0,errors:0,total:0,adaptations:[],reviews:0};
  for(const e of events){
    if(e.type==='session'){
      s.seconds+=e.seconds;
      for(const w of e.words)s.counts.set(w,(s.counts.get(w)||0)+1);
      if(e.vector)s.adaptations.push(e);
    }else if(e.type==='reading')s.pronounce[e.from]=e.to;
    else if(e.type==='review'){
      s.reviews++;s.total+=words(e.to).length;s.errors+=distance(words(e.shown),words(e.to));
      if(e.from!==e.to)s.fixes.set(e.from,e.to);else s.fixes.delete(e.from);
      for(const w of words(e.to))s.counts.set(w,Math.max(3,s.counts.get(w)||0));
    }
  }
  s.substitutions=phraseMemory(events);
  s.phrases=new Map();
  for(const e of events){
    if(e.type!=='review')continue;
    const tokens=words(e.to);
    for(let i=1;i<tokens.length;i++){
      const key=tokens[i-1]+' '+tokens[i];
      s.phrases.set(key,(s.phrases.get(key)||0)+1);
    }
  }
  s.known=new Set([...s.counts].filter(([w,n])=>w.length>1&&n>=3).map(([w])=>w));
  return s;
}
function personalize(raw,choices,s){
  if(s.fixes.has(raw))return s.fixes.get(raw);
  function score(text){
    const ts=words(text);
    return ts.reduce((sum,w,i)=>{
      const count=s.counts.get(w)||0;
      const pair=s.phrases.get(ts[i-1]+' '+w)||0;
      return sum+(s.known.has(w)?1+Math.min(.5,(count-3)*.05):0)+Math.min(2,pair);
    },0);
  }
  let selected=raw,top=score(raw),margin=0;
  for(const candidate of new Set(choices)){
    const value=score(candidate);
    if(value>top){margin=value-top;top=value;selected=candidate}
    else if(selected!==raw)margin=Math.min(margin,top-value);
  }
  return applyPhrases(margin>=.8?selected:raw,s.substitutions);
}
function adaptVoice(original,settings,history){
  if(!history.length)return original;
  let v=original;
  const clamp=(a,b,c)=>Math.max(a,Math.min(b,c));
  for(const e of history)v=average(v,e.vector,Math.min(.15,e.seconds/180));
  const mean=k=>history.reduce((sum,e)=>sum+e[k],0)/history.length;
  settings.speed=clamp(.65,settings.speed*clamp(.92,mean('tempo')/2.4,1.08),1.45);
  settings.pause=Math.round(clamp(0,settings.pause+clamp(-100,(mean('pause')-400)*.3,130),1200));
  settings.pitch=clamp(.8,settings.pitch*clamp(.95,1+(mean('range')-50)/1500,1.05),1.2);
  return average(original,v,.6);
}
// Fixed 20 ms frames. Prefer a quiet boundary before a hard split in continuous speech.
const EMPTY_F32=new Float32Array(0);
class PhraseDetector{
  constructor(emit){
    this.emit=emit;this.frames=[];this.pos=0;this.quiet=0;this.voice=0;this.rest=EMPTY_F32;
  }
  push(input){
    let data=input;
    if(this.rest.length){
      data=new Float32Array(this.rest.length+input.length);
      data.set(this.rest);data.set(input,this.rest.length);
    }
    let i=0;
    for(;i+320<=data.length;i+=320){
      const frame=data.subarray(i,i+320);
      let sum=0;for(let j=0;j<320;j++)sum+=frame[j]*frame[j];
      const rms=Math.sqrt(sum/320);
      this.pos+=20;this.frames.push({frame,rms});
      if(rms>.007){this.voice++;this.quiet=0}else this.quiet++;
      if(!this.voice&&this.frames.length>10)this.frames.shift();
      if(this.voice&&this.quiet>=22)this.flush();
      if(this.frames.length>=350){
        let cut=349;
        for(let j=270;j<349;j++)if(this.frames[j].rms<this.frames[cut].rms)cut=j;
        this.flush(cut+1);
      }
    }
    this.rest=i<data.length?data.slice(i):EMPTY_F32;
  }
  flush(n=this.frames.length){
    const start=this.pos-this.frames.length*20;
    const part=this.frames.splice(0,n);
    let voiced=0;
    for(let i=0;i<part.length;i++)if(part[i].rms>.007)voiced++;
    if(voiced>=8){
      const pcm=new Float32Array(n*320);
      for(let i=0;i<n;i++)pcm.set(part[i].frame,i*320);
      this.emit({start,end:start+n*20,pcm});
    }
    let rem=0;
    for(let i=0;i<this.frames.length;i++)if(this.frames[i].rms>.007)rem++;
    this.voice=rem;this.quiet=0;
  }
}
