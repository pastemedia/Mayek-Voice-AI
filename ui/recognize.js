'use strict';
// Reuse the offline runtime and speaker encoder in a worker separate from narration.
importScripts('speech.js');
let pieces;
function decode(logits,frames) {
  let prev=-1, text='', sum=0, tokens=0;
  const alternatives=[];
  for(let t=0;t<frames;t++){
    const offset=t*257;
    let first=256,second=0,firstVal=logits[offset+256],secondVal=logits[offset];
    for(let k=0;k<256;k++){
      const v=logits[offset+k];
      if(v>firstVal){second=first;secondVal=firstVal;first=k;firstVal=v}
      else if(k!==first&&v>secondVal){second=k;secondVal=v}
    }
    if(first!==prev&&first!==256&&first!==0){
      const gap=firstVal-secondVal;
      if(second!==256&&second!==0&&gap<1.25)
        alternatives.push({pos:text.length,from:pieces[first],to:pieces[second]});
      text+=pieces[first];sum+=Math.exp(firstVal);tokens++;
    }
    prev=first;
  }
  const clean=s=>s.replaceAll('▁',' ').trim();
  return {raw:clean(text),score:sum/Math.max(tokens,1),
    choices:alternatives.map(a=>clean(text.slice(0,a.pos)+a.to+text.slice(a.pos+a.from.length)))};
}
function measure(pcm){
  let clipped=0;
  const levels=[],pitches=[];
  for(let i=0;i+640<=pcm.length;i+=640){
    let energy=0;
    for(let j=i;j<i+640;j++){const v=pcm[j];energy+=v*v;if(v>.99||v<-.99)clipped++}
    levels.push(Math.sqrt(energy/640));
    if(energy<.1)continue;
    let best=.65,lag=0;
    for(let d=45;d<=222;d+=2){
      let dot=0,den=0;
      for(let j=i;j<i+400;j+=3){
        const a=pcm[j],b=pcm[j+d];dot+=a*b;den+=a*a+b*b;
      }
      if(den>0){
        const r=2*dot/den;
        if(r>best+.015){best=r;lag=d}
      }
    }
    if(lag)pitches.push(16000/lag);
  }
  levels.sort((a,b)=>a-b);pitches.sort((a,b)=>a-b);
  const loud=levels[Math.floor(levels.length*.9)]||0;
  const q=f=>pitches[Math.floor(pitches.length*f)]||0;
  const clear=loud>.012&&levels[Math.floor(levels.length*.1)]<loud*.28&&
    clipped<pcm.length*.003&&pitches.length>5&&q(.9)<2.35*q(.1);
  return {loud,clear,hz:q(.5),range:q(.9)-q(.1)};
}
async function identity(pcm){
  const sample=new Float32Array(Math.floor(pcm.length*22050/16000));
  for(let i=0;i<sample.length;i++){
    const t=i*16000/22050,j=Math.floor(t);
    sample[i]=pcm[j]+((pcm[j+1]??pcm[j])-pcm[j])*(t-j);
  }
  return reference(spectrogram(sample,true),true);
}
self.onmessage=async({data:{pcm,adapt}})=>{
  try{
    const stats=measure(pcm);
    if(stats.loud<.003)return postMessage({raw:'',choices:[],score:0,clear:false});
    if(!pieces)pieces=(await (await fetch('vocab.txt')).text()).trim().split(/\r?\n/).map(s=>s.split(' ')[0]);
    const {features,features_lens}=await run('features',{
      waveforms:tensor(pcm,[1,pcm.length]),
      waveforms_lens:new ort.Tensor('int64',BigInt64Array.of(BigInt(pcm.length)),[1])
    });
    const {logprobs}=await run('recognizer',{audio_signal:features,length:features_lens});
    const result=decode(logprobs.data,Math.ceil(Number(features_lens.data[0])/4));
    if(adapt&&stats.clear&&result.score>=.75&&pcm.length>=48000){
      const mid=Math.floor(pcm.length/2);
      stats.speakers=[await identity(pcm.subarray(0,mid)),await identity(pcm.subarray(mid))];
    }
    postMessage({...result,...stats});
  }catch(e){postMessage({error:String(e.message||e)})}
};
