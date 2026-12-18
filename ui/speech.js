'use strict';
importScripts('ort.wasm.min.js','fft.js');
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('.',location.href).href;
const rate=22050, nets={};
const tensor=(data,dims)=>new ort.Tensor('float32',data,dims);
async function run(name,input){
  if(!nets[name]){
    postMessage({status:'Loading '+name+' model…'});
    nets[name]=await ort.InferenceSession.create(name+'.onnx',{executionProviders:['wasm'],enableCpuMemArena:false});
  }
  return nets[name].run(input);
}
function spectrogram(pcm){
  const fft=new FFT(1024), frame=new Float32Array(1024), spectrum=fft.createComplexArray();
  const count=Math.floor(pcm.length/256), data=new Float32Array(count*513);
  const win=frame.map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/1024));
  for(let i=0;i<count;i++){
    for(let j=0;j<1024;j++){
      const k=Math.abs(i*256+j-384);
      frame[j]=win[j]*pcm[k>=pcm.length?2*pcm.length-k-2:k];
    }
    fft.realTransform(spectrum,frame);
    for(let j=0;j<513;j++)data[j*count+i]=Math.sqrt(spectrum[2*j]**2+spectrum[2*j+1]**2+1e-6);
  }
  return tensor(data,[1,513,count]);
}
async function reference(spec){
  const n=spec.dims[2], frames=new Float32Array(n*513);
  for(let j=0;j<513;j++)for(let i=0;i<n;i++)frames[i*513+j]=spec.data[j*n+i];
  return (await run('reference',{frames:tensor(frames,[1,n,513])})).embedding.data;
}
async function profile(pcm){
  if(pcm.length<29.9*rate||pcm.length>60.1*rate) throw Error('Use 30–60 seconds of speech.');
  let clipped=0;
  const levels=[];
  for(let i=0;i+2205<=pcm.length;i+=2205){
    let power=0;
    for(let j=i;j<i+2205;j++){power+=pcm[j]**2;if(Math.abs(pcm[j])>.995)clipped++}
    levels.push(Math.sqrt(power/2205));
  }
  levels.sort((a,b)=>a-b);
  const loud=levels[Math.floor(.9*levels.length)];
  if(loud<.01||levels.filter(x=>x>loud*.2).length<100)throw Error('Too little clear speech. Move closer to the microphone.');
  if(clipped>pcm.length*.01||levels[5]>loud*.5)throw Error('Clipping or high background noise. Record again in a quiet room.');
  const embedding=new Float32Array(256);
  let count=0;
  for(let i=0;i+4*rate<=pcm.length;i+=5*rate){
    const chunk=pcm.subarray(i,i+5*rate);
    if(!chunk.some(x=>Math.abs(x)>loud))continue;
    const v=await reference(spectrogram(chunk));
    for(let k=0;k<256;k++)embedding[k]+=v[k];
    count++;
  }
  if(!count)throw Error('No usable voice detected.');
  return embedding.map(x=>x/count);
}
async function speak(line,vocab,opt){
  const ids=[...line].map(c=>vocab[c]);
  const encode=pitch=>run('encode',{
    tokens:new ort.Tensor('int32',Int32Array.from(ids),[1,ids.length]),
    speaker:new ort.Tensor('int32',Int32Array.of(opt.speaker),[1]),
    pitch:tensor(Float32Array.of(pitch),[1])
  });
  const {features,duration}=await encode(opt.pitch);
  // Blend pitch-conditioned features through the last syllables, without resampling the waveform.
  if(opt.natural&&line.length>=4&&/[.?!]$/.test(line)){
    const factor=line.endsWith('?')?1.055:line.endsWith('!')?1.025:.97;
    const alt=(await encode(opt.pitch*factor)).features.data;
    const start=Math.max(0,line.length-7);
    for(let j=start;j<line.length;j++){
      const weight=.5-.5*Math.cos(Math.PI*(j-start)/(line.length-start-1));
      for(let k=j*512;k<(j+1)*512;k++)features.data[k]+=weight*(alt[k]-features.data[k]);
    }
  }
  const repeats=durationFrames(duration.data,line,opt);
  const n=repeats.reduce((a,b)=>a+b,0);
  if(!Number.isFinite(n)||n>1800)throw Error('Split this sentence into shorter lines.');
  const buf=new Float32Array(n*512);
  let off=0;
  repeats.forEach((r,i)=>{while(r--){buf.set(features.data.subarray(i*512,i*512+512),off);off+=512}});
  const {mel}=await run('decode',{frames:tensor(buf,[1,n,512])});
  let audio=(await run('vocoder',{mel})).audio.data;
  if(opt.target){
    const spec=spectrogram(audio);
    const src=await reference(spec);
    audio=(await run('convert',{spec,source:tensor(src,[1,256,1]),target:tensor(opt.target,[1,256,1])})).audio.data;
  }
  return finishAudio(audio,opt.volume,opt.natural);
}
function mp3(samples){
  if(typeof lamejs==='undefined')importScripts('lame.min.js');
  const enc=new lamejs.Mp3Encoder(1,rate,96), parts=[];
  for(let i=0;i<samples.length;i+=1152)parts.push(enc.encodeBuffer(samples.subarray(i,i+1152)));
  parts.push(enc.flush());
  return new Blob(parts,{type:'audio/mpeg'});
}
self.onmessage=async({data:d})=>{
  try{
    if(d.pcm)return postMessage({embedding:await profile(d.pcm)});
    if(d.samples)return postMessage({mp3:mp3(d.samples)});
    if(typeof durationFrames==='undefined')importScripts('fit.js','prosody.js');
    const vocab=await (await fetch('tokens.json')).json();
    const bad=[...new Set([...d.lines.join('')].filter(c=>vocab[c]===undefined))];
    if(bad.length)throw Error('Replace unsupported characters in the dictionary: '+bad.join(' '));
    for(let i=0;i<d.lines.length;i++){
      postMessage({status:'Speaking '+(i+1)+' of '+d.lines.length+'…'});
      const chunk=await speak(d.lines[i],vocab,d);
      postMessage({chunk},[chunk.buffer]);
    }
    postMessage({done:true});
  }catch(e){postMessage({error:e.message||String(e)})}
};
