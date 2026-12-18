"""Segment, transcribe (via local IndicConformer), filter, and extract FastPitch features from unlabeled Manipuri audio."""
import json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import onnx, onnxruntime as ort
from voice_features import contour

def segment_16k(pcm):
    # 20 ms (320-sample) frames; split on quiet boundaries, prefer 1.2s-7.5s phrases.
    n=len(pcm)//320
    frames=pcm[:n*320].reshape(n,320)
    rms=np.sqrt((frames*frames).mean(axis=1))
    thresh=max(.012,float(np.percentile(rms,20))*1.8)
    clips=[];start=None;quiet=0;voiced=0
    for i,r in enumerate(rms):
        if r>thresh:
            if start is None:start=max(0,i-4)
            voiced+=1;quiet=0
        elif start is not None:
            quiet+=1
            if quiet>=18: # 360 ms pause
                if voiced>=40:clips.append((start*320,min(n,i-quiet+6)*320))
                start=None;quiet=0;voiced=0
        if start is not None and i-start>=360: # 7.2 s cap: cut at quietest frame in last 1.5s
            lo=start+260
            cut=lo+int(np.argmin(rms[lo:i+1]))
            if voiced>=40:clips.append((start*320,(cut+1)*320))
            start=cut+1 if r>thresh else None;quiet=0;voiced=0
    if start is not None and voiced>=40:
        clips.append((start*320,n*320))
    return clips

_FEAT=None;_REC=None;_PIECES=None

def _init_asr(pieces):
    global _FEAT,_REC,_PIECES
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    _FEAT=ort.InferenceSession('assets/features.onnx',opt,providers=['CPUExecutionProvider'])
    _REC=ort.InferenceSession('assets/recognizer.onnx',opt,providers=['CPUExecutionProvider'])
    _PIECES=pieces

def _transcribe_chunk(pcm16):
    # Reject music/heavy background noise via frame-level SNR (10th vs 90th percentile RMS).
    n=len(pcm16)//640
    if n<15:return None
    rms=np.sqrt((pcm16[:n*640].reshape(n,640)**2).mean(axis=1))
    p10,p90=np.percentile(rms,[10,90])
    if p90<.02 or p10>p90*.32:return None
    feats,flens=_FEAT.run(None,dict(waveforms=pcm16[None,:],waveforms_lens=np.array([len(pcm16)],np.int64)))
    logp=_REC.run(None,dict(audio_signal=feats,length=flens))[0][0]
    T=int((int(flens[0])+3)//4)
    ids=logp[:T].argmax(axis=1)
    prev=-1;toks=[];prob_sum=0.0
    for t,k in enumerate(ids):
        k=int(k)
        if k!=prev and k!=256 and k!=0:
            toks.append(_PIECES[k])
            prob_sum+=float(np.exp(logp[t,k]))
        prev=k
    if not toks:return None
    raw=''.join(toks).replace('▁',' ').strip()
    score=prob_sum/len(toks)
    info=contour(pcm16[::2])
    if info is None:return None
    span,hz=info
    med_hz=float(np.nanmedian(hz))
    return dict(raw=raw,score=score,span=float(span),hz=hz.astype(np.float32),med_hz=med_hz)

def normalize_mayek_batch(lines):
    script="""
const fs=require('node:fs'),vm=require('node:vm');
const {prepare}=vm.runInNewContext(['ui/script.js','ui/learning.js','ui/fit.js','ui/adaptation.js','ui/normalize.js']
  .map(f=>fs.readFileSync(f,'utf8')).join('\\n')+';({prepare})');
const input=JSON.parse(fs.readFileSync(0,'utf8'));
process.stdout.write(JSON.stringify(input.map(s=>prepare(s,{}))));
"""
    res=subprocess.run(['node','-e',script],input=json.dumps(lines),text=True,capture_output=True,check=True)
    return json.loads(res.stdout)

def main():
    audio_path=Path(sys.argv[1])
    out_path=Path(sys.argv[2]) if len(sys.argv)>2 else Path('build/tuning/drive-extra.npz')
    x,sr=sf.read(audio_path,dtype='float32')
    if x.ndim>1:x=x.mean(axis=1)
    if sr!=16000:
        g=int(np.gcd(16000,sr))
        x=resample_poly(x,16000//g,sr//g).astype(np.float32)
    clips=segment_16k(x)
    print(f'Segmented {len(x)/16000/60:.2f} min into {len(clips)} candidate phrases',flush=True)
    pieces=[line.split(' ')[0] for line in Path('assets/vocab.txt').read_text().strip().splitlines()]
    chunks=[x[a:b] for a,b in clips]
    workers=min(os.cpu_count() or 1,4)
    results=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=_init_asr,initargs=(pieces,)) as pool:
        for idx,r in enumerate(pool.map(_transcribe_chunk,chunks),1):
            if r is not None:results.append(r)
            if idx%100==0 or idx==len(chunks):
                print(f'Transcribed {idx}/{len(chunks)} (passed SNR+pitch: {len(results)})',flush=True)
    if not results:
        print('No clean speech clips found.');return
    scores=np.array([r['score'] for r in results])
    print(f'Confidence quantiles (25/50/75/90%): {np.percentile(scores,[25,50,75,90]).round(3)}',flush=True)
    # Keep only high-confidence clear speech phrases.
    kept=[r for r in results if r['score']>=.80 and len(r['raw'])>=6]
    print(f'Kept {len(kept)}/{len(results)} clips with score>=0.80',flush=True)
    if not kept:return
    texts=normalize_mayek_batch([r['raw'] for r in kept])
    vocab=json.loads(Path('assets/tokens.json').read_text())
    # Load base encoder to extract hidden states for each kept phrase.
    m=onnx.load('build/tuning/base.onnx')
    for idx in (22,26):
        m.graph.output.append(onnx.helper.make_tensor_value_info(f'/Transpose_{idx}_output_0',1,[1,256,None]))
    m.graph.output.append(onnx.helper.make_tensor_value_info('/Conv_17_output_0',1,[1,1,None]))
    opt=ort.SessionOptions();opt.intra_op_num_threads=2
    enc=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    recs=[]
    for r,text in zip(kept,texts):
        if len(text)<6 or any(c not in vocab for c in text):continue
        # Assign clear speaker pitch band: <=155 Hz male (1), >=185 Hz female (0); skip ambiguous band.
        if r['med_hz']<=155:speaker=1
        elif r['med_hz']>=185:speaker=0
        else:continue
        tokens=np.array([[vocab[c] for c in text]],np.int32)
        _,d,h,g,p=enc.run(None,dict(tokens=tokens,speaker=np.array([speaker],np.int32),pitch=np.ones(1,'f')))
        d=d.ravel().astype(np.float32);p=p.ravel().astype(np.float32)
        h_mat=h[0].T.astype(np.float32);g_mat=g[0].T.astype(np.float32)
        d_sec=float(np.rint(np.clip(d,1,75)).sum()*256/22050)
        # Reject mismatched ASR/duration outliers (>2x duration mismatch).
        ratio=r['span']/max(d_sec,.1)
        if ratio<.55 or ratio>1.85:continue
        d_pos=np.maximum(d,1)
        dur_feat=(((d+1)@h_mat)/d_pos.sum()).astype(np.float32)
        pos=(np.cumsum(d_pos)-d_pos/2)/d_pos.sum()
        centers=np.linspace(.1,.9,6)
        logits=-.5*((pos[None]-centers[:,None])/.085)**2
        logits-=logits.max(axis=1,keepdims=True)
        w=np.exp(logits);w/=w.sum(axis=1,keepdims=True)
        hz=r['hz'];times=np.linspace(0,1,len(hz))
        pw_g=[];pw_p=[];pw_hz=[]
        for center,wi in zip(centers,w):
            voiced=hz[(abs(times-center)<.095)&np.isfinite(hz)]
            if len(voiced)>=5:
                pw_g.append((wi@g_mat).astype(np.float32))
                pw_p.append(float(wi@p))
                pw_hz.append(float(np.median(voiced)))
        recs.append(dict(speaker=speaker,span=r['span'],dur_feat=dur_feat,d_sec=d_sec,text=text,score=r['score'],med_hz=r['med_hz'],
                         pw_g=np.asarray(pw_g,np.float32) if pw_g else np.zeros((0,256),np.float32),
                         pw_p=np.asarray(pw_p,np.float32),pw_hz=np.asarray(pw_hz,np.float32)))
    print(f'Usable aligned Drive clips: {len(recs)} (female={sum(r["speaker"]==0 for r in recs)}, male={sum(r["speaker"]==1 for r in recs)})',flush=True)
    for r in recs[:5]:
        print(f'  sample [sp={r["speaker"]} {r["med_hz"]:.0f}Hz conf={r["score"]:.2f} span={r["span"]:.2f}s]: {r["text"]}',flush=True)
    if not recs:return
    np.savez(out_path,
             speaker=np.array([r['speaker'] for r in recs],np.int32),
             span=np.array([r['span'] for r in recs],np.float32),
             dur_feat=np.stack([r['dur_feat'] for r in recs]),
             d_sec=np.array([r['d_sec'] for r in recs],np.float32),
             pw_speaker=np.concatenate([np.full(len(r['pw_p']),r['speaker'],np.int32) for r in recs]),
             pw_g=np.concatenate([r['pw_g'] for r in recs],axis=0),
             pw_p=np.concatenate([r['pw_p'] for r in recs]),
             pw_hz=np.concatenate([r['pw_hz'] for r in recs]))
    print('Saved',out_path,flush=True)

if __name__=='__main__':main()
