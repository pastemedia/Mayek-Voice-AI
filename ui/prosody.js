'use strict';
function clampValue(low,x,high){return Math.min(high,Math.max(low,x))}
function sentenceTiming(line,voice,frames){
  const timing=acousticFit.timing[voice];
  const count=line.replace(/[^\p{L}\p{N}\p{M}]/gu,'').length;
  const prediction=timing.offset+count*timing.slope;
  const estimate=frames*256/22050;
  // Preserve the acoustic model's rhythm. Apply at most 10% duration adjustment.
  return clampValue(.90,1+.45*(prediction/Math.max(.05,estimate)-1),1.10);
}
function pauseMs(line,opt){
  if(!opt.natural)return opt.pause;
  const scale=clampValue(.85,acousticFit.timing[opt.speaker].pause/200,1.15);
  const strength=/[?!]$/.test(line)?1.16:/\.$/.test(line)?1:/[;:]$/.test(line)?.68:.41;
  return Math.round(opt.pause*strength*scale);
}
function durationFrames(duration,line,opt){
  const stretch=opt.natural?sentenceTiming(line,opt.speaker,duration.reduce((s,x)=>s+Math.max(1,x),0)):1;
  return Array.from(duration,(v,i)=>{
    let factor=stretch;
    if(opt.natural){
      if(/[,;:]/.test(line[i]))factor*=1.13;
      if(i>=line.length-3&&/[.?!]$/.test(line))factor*=1.045;
    }
    return clampValue(1,Math.round(v*factor/opt.speed),75);
  });
}
function finishAudio(audio,volume,natural){
  const len=audio.length;
  let peak=0,energy=0,count=0;
  for(let i=0;i<len;i++){
    const v=audio[i],a=v<0?-v:v;
    if(a>peak)peak=a;
    if(a>.008){energy+=v*v;count++}
  }
  if(!Number.isFinite(peak)||peak<=.001)throw Error('No speech generated. Check pronunciation.');
  const scale=(natural?Math.min(.14/Math.sqrt(energy/Math.max(count,1)||.01),.98/peak):.9155/peak)*volume;
  const edgeIn=Math.min(176,Math.floor(len/3)),edgeOut=Math.min(550,Math.floor(len/3)),tail=len-edgeOut;
  const out=new Int16Array(len);
  for(let i=0;i<len;i++){
    let value=audio[i]*scale;
    if(natural){
      if(edgeIn>0&&i<edgeIn){
        value*=.5-.5*Math.cos(Math.PI*i/edgeIn);
      }else if(edgeOut>0&&i>=tail){
        value*=.5-.5*Math.cos(Math.PI*(len-i-1)/edgeOut);
      }
      const a=value<0?-value:value;
      if(a>.9)value=(value<0?-1:1)*(.9+.099*Math.tanh((a-.9)/.099));
    }
    out[i]=Math.round(clampValue(-1,value,1)*32767);
  }
  return out;
}

// The predictor returns a standardized pitch, which can be negative. The encoder
// adds (curve - 1) before the pitch embedding convolution, once per token.
function pitchCurve(line,opt){
  const base=1+(opt.pitch-1)*1.8;
  const curve=new Float32Array(line.length).fill(base);
  if(!opt.natural||line.length<4)return curve;
  const ending=line.at(-1);
  // Gentle declination across longer declarative lines prevents monotone delivery.
  if(line.length>=12&&ending!=='?'&&ending!=='!'){
    const span=line.length-1;
    for(let i=0;i<line.length;i++)curve[i]+=.02*Math.cos(Math.PI*i/span);
  }
  // Subtle continuation lift before internal commas or semicolons.
  for(let i=3;i<line.length-1;i++){
    if(line[i]===','||line[i]===';'){
      for(let j=i-3;j<i;j++){
        const t=(j-(i-3))/2;
        curve[j]+=.04*(.5-.5*Math.cos(Math.PI*t));
      }
    }
  }
  const change=ending==='?'?.19:ending==='!'?.09:(ending===','||ending===';')?.055:ending==='.'?-.035:0;
  if(change){
    const start=Math.max(0,line.length-7);
    for(let i=start;i<line.length;i++){
      const t=(i-start)/(line.length-1-start);
      curve[i]+=change*(.5-.5*Math.cos(Math.PI*t));
    }
  }
  return curve;
}
