"""Extract supervision locally. Expects the 0.3.1 encoder and IndicTTS Manipuri shards 0 and 2."""
import io, sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import pyarrow.parquet as pq
import soundfile as sf
import onnx, onnxruntime as ort

def contour(x):
    # 40 ms normalized autocorrelation, sampled every 10 ms at 8 kHz.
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

def extract():
    base=Path('build/tuning/base.onnx')
    assert hashlib.sha256(base.read_bytes()).hexdigest()=='378f38f2f45ede91b69bfeaf6da7ec5928993dbef50172170ac0cc891c76c228'
    m=onnx.load(base)
    for idx in (22,26):
        m.graph.output.append(onnx.helper.make_tensor_value_info(f'/Transpose_{idx}_output_0',1,[1,256,None]))
    m.graph.output.append(onnx.helper.make_tensor_value_info('/Conv_17_output_0',1,[1,1,None]))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    enc=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    vocab=json.loads(Path('assets/tokens.json').read_text())
    seen=set()
    for speaker,path in enumerate(sys.argv[1:3]):
        shard=pq.ParquetFile(path)
        for group in ((0,) if '--audit' in sys.argv else (1,2,3)):
            rows=shard.read_row_group(group).to_pylist()
            assert len(rows)==100
            for i,row in enumerate(rows):
                text=row['text']
                data=row['audio']['bytes']
                ident=hashlib.sha256(data).hexdigest()
                assert ident not in seen and int(row['gender'])==speaker
                seen.add(ident)
                x,sr=sf.read(io.BytesIO(data),dtype='float32')
                info=contour(resample_poly(x,8000,sr))
                if info is None:continue
                span,hz=info
                tokens=np.array([[vocab[c] for c in text]],np.int32)
                _,d,h,g,p=enc.run(None,dict(tokens=tokens,speaker=np.array([speaker],np.int32),pitch=np.ones(1,'f')))
                split='audit' if group==0 else ('train' if group<3 or i<50 else 'test')
                np.savez(f'build/tuning/{split}-{speaker}-{group}-{i:02}.npz',span=span,hz=hz,text=text,
                         d=d.ravel(),p=p.ravel(),h=h[0].T,g=g[0].T,speaker=speaker)
            print(speaker,group,flush=True)
if __name__=='__main__':extract()
