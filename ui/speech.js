'use strict';
importScripts('ort.wasm.min.js','fft.js');
// WebViews without shared memory retain the single-threaded path.
ort.env.wasm.numThreads=self.crossOriginIsolated&&typeof SharedArrayBuffer==='function'&&
  navigator.hardwareConcurrency>=4?2:1;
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
let stftFft,stftWin,stftFrame,stftSpectrum;
function spectrogram(pcm,transposed=false){
  if(!stftFft){
    stftFft=new FFT(1024);
    stftFrame=new Float32Array(1024);
    stftSpectrum=stftFft.createComplexArray();
    stftWin=new Float32Array(1024);
    for(let i=0;i<1024;i++)stftWin[i]=0.5-0.5*Math.cos(2*Math.PI*i/1024);
  }
  const len=pcm.length,count=Math.floor(len/256),data=new Float32Array(count*513);
  const frame=stftFrame,win=stftWin,spectrum=stftSpectrum;
  for(let i=0;i<count;i++){
    const base=i*256-384;
    if(base>=0&&base+1024<=len){
      for(let j=0;j<1024;j++)frame[j]=win[j]*pcm[base+j];
    }else{
      for(let j=0;j<1024;j++){
        const k=Math.abs(base+j);
        frame[j]=win[j]*pcm[k>=len?2*len-k-2:k];
      }
    }
    stftFft.realTransform(spectrum,frame);
    if(transposed){
      const row=i*513;
      for(let j=0;j<513;j++){
        const re=spectrum[2*j],im=spectrum[2*j+1];
        data[row+j]=Math.sqrt(re*re+im*im+1e-6);
      }
    }else{
      for(let j=0;j<513;j++){
        const re=spectrum[2*j],im=spectrum[2*j+1];
        data[j*count+i]=Math.sqrt(re*re+im*im+1e-6);
      }
    }
  }
  return tensor(data,transposed?[1,count,513]:[1,513,count]);
}
async function reference(spec,transposed=false){
  if(transposed)return (await run('reference',{frames:spec})).embedding.data;
  const n=spec.dims[2], frames=new Float32Array(n*513), src=spec.data;
  for(let j=0;j<513;j++)for(let i=0;i<n;i++)frames[i*513+j]=src[j*n+i];
  return (await run('reference',{frames:tensor(frames,[1,n,513])})).embedding.data;
}
async function profile(pcm){
  if(pcm.length<29.9*rate||pcm.length>60.1*rate) throw Error('Use 30–60 seconds of speech.');
  let clipped=0;
  const levels=[];
  for(let i=0;i+2205<=pcm.length;i+=2205){
    let power=0;
    for(let j=i;j<i+2205;j++){const v=pcm[j];power+=v*v;if(v>.995||v<-.995)clipped++}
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
    let active=false;
    for(let j=0;j<chunk.length;j++){const v=chunk[j];if(v>loud||v<-loud){active=true;break}}
    if(!active)continue;
    const v=await reference(spectrogram(chunk,true),true);
    for(let k=0;k<256;k++)embedding[k]+=v[k];
    count++;
  }
  if(!count)throw Error('No usable voice detected.');
  for(let k=0;k<256;k++)embedding[k]/=count;
  return embedding;
}
async function speak(line,vocab,opt){
  const ids=[...line].map(c=>vocab[c]);
  const pitch=pitchCurve(line,opt);
  const {features,duration}=await run('encode',{
    tokens:new ort.Tensor('int32',Int32Array.from(ids),[1,ids.length]),
    speaker:new ort.Tensor('int32',Int32Array.of(opt.speaker),[1]),
    pitch:tensor(pitch,[pitch.length])
  });
  const repeats=durationFrames(duration.data,line,opt);
  const n=repeats.reduce((a,b)=>a+b,0);
  if(!Number.isFinite(n)||n>1800)throw Error('Split this sentence into shorter lines.');
  const buf=new Float32Array(n*512),feat=features.data;
  let off=0;
  for(let i=0;i<repeats.length;i++){
    const slice=feat.subarray(i*512,i*512+512);
    for(let r=repeats[i];r>0;r--){buf.set(slice,off);off+=512}
  }
  const {mel}=await run('decode',{frames:tensor(buf,[1,n,512])});
  let audio=(await run('vocoder',{mel})).audio.data;
  if(opt.target){
    const spec=spectrogram(audio);
    const src=await reference(spec);
    audio=(await run('convert',{spec,source:tensor(src,[1,256,1]),target:tensor(opt.target,[1,256,1])})).audio.data;
  }
  return audio;
}
// Cache raw built-in speech only. Volume and inter-sentence pauses are applied later.
const rendered=new Map(),maxAudioBytes=8*1024*1024;
let audioBytes=0,vocabulary;
async function render(line,vocab,opt){
  const key=JSON.stringify([line,opt.speaker,opt.natural,opt.speed,opt.pitch]);
  let audio=opt.target?null:rendered.get(key);
  if(audio){
    rendered.delete(key);rendered.set(key,audio);
  }else{
    audio=await speak(line,vocab,opt);
    if(!opt.target&&audio.byteLength<=maxAudioBytes){
      while(audioBytes+audio.byteLength>maxAudioBytes||rendered.size>=96){
        const first=rendered.keys().next().value;
        audioBytes-=rendered.get(first).byteLength;rendered.delete(first);
      }
      // Do not retain a view into an inference buffer between calls.
      rendered.set(key,audio.slice());audioBytes+=audio.byteLength;
    }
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
    const vocab=vocabulary??=await (await fetch('tokens.json')).json();
    const bad=[...new Set([...d.lines.join('')].filter(c=>vocab[c]===undefined))];
    if(bad.length)throw Error('Replace unsupported characters in the dictionary: '+bad.join(' '));
    for(let i=0;i<d.lines.length;i++){
      postMessage({status:'Speaking '+(i+1)+' of '+d.lines.length+'…'});
      const chunk=await render(d.lines[i],vocab,d);
      postMessage({chunk},[chunk.buffer]);
    }
    postMessage({done:true});
  }catch(e){postMessage({error:e.message||String(e)})}
};
