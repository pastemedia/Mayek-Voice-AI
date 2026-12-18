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
  let peak=0,energy=0,count=0;
  for(const v of audio){
    peak=Math.max(peak,Math.abs(v));
    if(Math.abs(v)>.008){energy+=v*v;count++}
  }
  if(!Number.isFinite(peak)||peak<=.001)throw Error('No speech generated. Check pronunciation.');
  const gain=natural?Math.min(.14/Math.sqrt(energy/Math.max(count,1)||.01),.98/peak):.9155/peak;
  const edge=Math.min(176,Math.floor(audio.length/3));
  return Int16Array.from(audio,(v,i)=>{
    let value=v*gain*volume;
    if(natural){
      const ramp=Math.min(i,audio.length-i-1,edge)/edge;
      value*=.5-.5*Math.cos(Math.PI*ramp);
      if(Math.abs(value)>.9)value=Math.sign(value)*(.9+.099*Math.tanh((Math.abs(value)-.9)/.099));
    }
    return Math.round(clampValue(-1,value,1)*32767);
  });
}

// The predictor returns a standardized pitch, which can be negative. The encoder
// adds (curve - 1) before the pitch embedding convolution, once per token.
function pitchCurve(line,opt){
  const base=1+(opt.pitch-1)*1.8;
  const curve=new Float32Array(line.length).fill(base);
  if(!opt.natural||line.length<4)return curve;
  const ending=line.at(-1);
  const change=ending==='?'?.19:ending==='!'?.09:ending==='.'?-.035:0;
  const start=Math.max(0,line.length-7);
  for(let i=start;i<line.length;i++){
    const t=(i-start)/(line.length-1-start);
    curve[i]+=change*(.5-.5*Math.cos(Math.PI*t));
  }
  return curve;
}
