"""Extract supervision locally across all IndicTTS Manipuri shards with resumable per-group caching."""
import io, sys, json, hashlib, os, pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import pyarrow.parquet as pq
import soundfile as sf
import onnx, onnxruntime as ort

def contour(x):
    # 40 ms normalized autocorrelation, sampled every 10 ms at 8 kHz.
    if len(x)<320:return None
    frames=np.lib.stride_tricks.sliding_window_view(x,320)[::80].copy()
    frames-=frames.mean(1,keepdims=True)
    energy=np.cumsum(np.pad(frames**2,((0,0),(1,0))),axis=1)
    level=np.sqrt(energy[:,-1]/320)
    voiced=np.flatnonzero(level>max(.003,np.percentile(level,90)*.085))
    if len(voiced)<20:return None
    lo,hi=voiced[0],voiced[-1]+1
    corr=np.fft.irfft(abs(np.fft.rfft(frames,640))**2)[:,:116]
    denom=energy[:,320:321]-energy[:,:116]+energy[:,320:204:-1]
    corr=2*corr/np.maximum(denom,1e-8)
    peaks=(corr[:,1:-1]>corr[:,:-2])&(corr[:,1:-1]>=corr[:,2:])
    values=np.where(peaks,corr[:,1:-1],0)
    values[:,:18]=0
    # Prefer the shortest strong period to reject subharmonics.
    lag=(values>=np.maximum(.66,.90*values.max(1,keepdims=True))).argmax(1)+1
    good=(lag>1)&(level>max(.005,np.percentile(level,90)*.12))
    pitch=np.where(good,8000/lag,np.nan)[lo:hi]
    if np.isfinite(pitch).sum()<12:return None
    mid=np.nanmedian(pitch)
    pitch[(pitch<mid*.62)|(pitch>mid*1.6)]=np.nan
    return (hi-lo+3)*.01,pitch

_ENC=None
_VOCAB=None

def _init_worker(model_bytes,vocab):
    global _ENC,_VOCAB
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.inter_op_num_threads=1
    _ENC=ort.InferenceSession(model_bytes,opt,providers=['CPUExecutionProvider'])
    _VOCAB=vocab

def _process_group(args):
    shard_idx,path,group,mode,cache_path=args
    cp=Path(cache_path)
    if cp.exists():
        return shard_idx,group,mode,True
    shard=pq.ParquetFile(path)
    rows=shard.read_row_group(group).to_pylist()
    out=[]
    for i,row in enumerate(rows):
        text=row['text']
        if not text or any(c not in _VOCAB for c in text):continue
        speaker=int(row['gender'])
        data=row['audio']['bytes']
        ident=hashlib.sha256(data).hexdigest()
        x,sr=sf.read(io.BytesIO(data),dtype='float32')
        if x.ndim>1:x=x.mean(axis=1)
        info=contour(resample_poly(x,8000,sr))
        if info is None:continue
        span,hz=info
        tokens=np.array([[_VOCAB[c] for c in text]],np.int32)
        _,d,h,g,p=_ENC.run(None,dict(tokens=tokens,speaker=np.array([speaker],np.int32),pitch=np.ones(1,'f')))
        d=d.ravel().astype(np.float32)
        p=p.ravel().astype(np.float32)
        h_mat=h[0].T.astype(np.float32)
        g_mat=g[0].T.astype(np.float32)
        d_pos=np.maximum(d,1)
        dur_feat=(((d+1)@h_mat)/d_pos.sum()).astype(np.float32)
        pos=(np.cumsum(d_pos)-d_pos/2)/d_pos.sum()
        centers=np.linspace(.1,.9,6)
        logits=-.5*((pos[None]-centers[:,None])/.085)**2
        logits-=logits.max(axis=1,keepdims=True)
        w=np.exp(logits);w/=w.sum(axis=1,keepdims=True)
        times=np.linspace(0,1,len(hz))
        pw_g=[];pw_p=[];pw_hz=[]
        for center,wi in zip(centers,w):
            voiced=hz[(abs(times-center)<.095)&np.isfinite(hz)]
            if len(voiced)>=5:
                pw_g.append((wi@g_mat).astype(np.float32))
                pw_p.append(float(wi@p))
                pw_hz.append(float(np.median(voiced)))
        rec=dict(shard=shard_idx,group=group,i=i,ident=ident,speaker=speaker,text=text,
                 span=float(span),d=d,p=p,dur_feat=dur_feat,
                 pw_g=np.asarray(pw_g,np.float32) if pw_g else np.zeros((0,256),np.float32),
                 pw_p=np.asarray(pw_p,np.float32),pw_hz=np.asarray(pw_hz,np.float32))
        if mode in ('audit','test'):
            rec['h']=h_mat;rec['g']=g_mat;rec['hz']=hz.astype(np.float32)
        out.append(rec)
    tmp=cp.with_suffix('.tmp')
    tmp.write_bytes(pickle.dumps(out,protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(cp)
    return shard_idx,group,mode,False

def extract():
    base=Path('build/tuning/base.onnx')
    m=onnx.load(base)
    nodes={n.output[0] for n in m.graph.node}
    assert {'/Transpose_22_output_0','/Transpose_26_output_0','/Conv_17_output_0'}<=nodes
    for idx in (22,26):
        m.graph.output.append(onnx.helper.make_tensor_value_info(f'/Transpose_{idx}_output_0',1,[1,256,None]))
    m.graph.output.append(onnx.helper.make_tensor_value_info('/Conv_17_output_0',1,[1,1,None]))
    model_bytes=m.SerializeToString()
    vocab=json.loads(Path('assets/tokens.json').read_text())
    args=sys.argv[1:]
    only_shards=None
    paths=[]
    i=0
    while i<len(args):
        if args[i]=='--shards':
            only_shards={int(x) for x in args[i+1].split(',')};i+=2
        else:
            paths.append(Path(args[i]));i+=1
    assert len(paths)>=2,'Pass shard parquet paths (e.g. 0.parquet 1.parquet 2.parquet)'
    last_idx=len(paths)-1
    out_dir=Path('build/tuning')
    cache_dir=out_dir/'rg'
    cache_dir.mkdir(parents=True,exist_ok=True)
    all_jobs=[]
    for s_idx,path in enumerate(paths):
        ng=pq.ParquetFile(path).num_row_groups
        for g in range(ng):
            if s_idx in (0,last_idx) and g==0:mode='audit'
            elif s_idx in (0,last_idx) and g==3:mode='test'
            else:mode='train'
            cp=str(cache_dir/f's{s_idx}_g{g:03}_{mode}.pkl')
            all_jobs.append((s_idx,str(path),g,mode,cp))
    run_jobs=[j for j in all_jobs if (only_shards is None or j[0] in only_shards) and not Path(j[4]).exists()]
    if run_jobs:
        workers=min(os.cpu_count() or 1,4)
        with ProcessPoolExecutor(max_workers=workers,initializer=_init_worker,initargs=(model_bytes,vocab)) as pool:
            done=0
            for _ in pool.map(_process_group,run_jobs):
                done+=1
                if done%15==0 or done==len(run_jobs):
                    print(f'Extracted {done}/{len(run_jobs)} new row groups',flush=True)
    if only_shards is not None:
        print(f'Cached shards {sorted(only_shards)}. Run without --shards to merge all splits.',flush=True)
        return
    for old in out_dir.glob('audit-*.npz'):old.unlink()
    audit_recs=[];test_recs=[];train_recs=[]
    for s_idx,_,g,mode,cp in all_jobs:
        recs=pickle.loads(Path(cp).read_bytes())
        if mode=='audit':audit_recs.extend(recs)
        elif mode=='test':
            for r in recs:
                if r['i']>=50:test_recs.append(r)
                else:train_recs.append(r)
        else:train_recs.extend(recs)
    held_texts={r['text'] for r in audit_recs}|{r['text'] for r in test_recs}
    held_hashes={r['ident'] for r in audit_recs}|{r['ident'] for r in test_recs}
    seen=set(held_hashes)
    clean_train=[]
    for r in train_recs:
        if r['text'] in held_texts or r['ident'] in seen:continue
        seen.add(r['ident'])
        clean_train.append(r)
    for r in audit_recs:
        np.savez(out_dir/f"audit-{r['speaker']}-{r['group']}-{r['i']:02}.npz",
                 span=r['span'],hz=r['hz'],text=r['text'],d=r['d'],p=r['p'],h=r['h'],g=r['g'],speaker=r['speaker'])
    np.savez(out_dir/'train-all.npz',
             speaker=np.array([r['speaker'] for r in clean_train],np.int32),
             span=np.array([r['span'] for r in clean_train],np.float32),
             dur_feat=np.stack([r['dur_feat'] for r in clean_train]),
             d_sec=np.array([np.rint(np.clip(r['d'],1,75)).sum()*256/22050 for r in clean_train],np.float32),
             pw_speaker=np.concatenate([np.full(len(r['pw_p']),r['speaker'],np.int32) for r in clean_train]),
             pw_g=np.concatenate([r['pw_g'] for r in clean_train],axis=0),
             pw_p=np.concatenate([r['pw_p'] for r in clean_train]),
             pw_hz=np.concatenate([r['pw_hz'] for r in clean_train]))
    def save_eval(name,recs):
        np.savez(out_dir/f'eval-{name}.npz',
                 count=len(recs),
                 speaker=np.array([r['speaker'] for r in recs],np.int32),
                 span=np.array([r['span'] for r in recs],np.float32),
                 d=np.array([r['d'] for r in recs],dtype=object),
                 p=np.array([r['p'] for r in recs],dtype=object),
                 h=np.array([r['h'] for r in recs],dtype=object),
                 g=np.array([r['g'] for r in recs],dtype=object),
                 hz=np.array([r['hz'] for r in recs],dtype=object),
                 text=np.array([r['text'] for r in recs],dtype=object))
    save_eval('test',test_recs)
    save_eval('audit',audit_recs)
    print(f'Saved clean splits: train={len(clean_train)} (f={sum(r["speaker"]==0 for r in clean_train)}, m={sum(r["speaker"]==1 for r in clean_train)}), test={len(test_recs)}, audit={len(audit_recs)}')

if __name__=='__main__':extract()
