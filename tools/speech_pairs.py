"""Produce offline supervision from audio using the frozen v0.2 front end.
Pass local IndicTTS Manipuri parquet shards 0 and 2. Group 0 is never trained on.
"""
import io,json,sys,hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
import pyarrow.parquet as pq
import onnxruntime as ort
from scipy.signal import resample_poly

opts=ort.SessionOptions()
opts.intra_op_num_threads=1
opts.inter_op_num_threads=1
opts.log_severity_level=3
def session(name):
    return ort.InferenceSession('assets/'+name+'.onnx',opts,providers=['CPUExecutionProvider'])
features, model = session('features'),session('recognizer')
vocab=[s.split()[0] for s in Path('assets/vocab.txt').read_text().splitlines()]
def extract(row):
    audio=row['audio']['bytes']
    x,rate=sf.read(io.BytesIO(audio),dtype='float32')
    pcm=resample_poly(x,16000,rate).astype(np.float32)
    f,n=features.run(None,{'waveforms':pcm[None],'waveforms_lens':np.array([len(pcm)],np.int64)})
    out,=model.run(None,{'audio_signal':f,'length':n})
    logits=out[0,:(n[0]+3)//4]
    seq=logits.argmax(axis=1)
    ids=[v for j,v in enumerate(seq) if v not in (0,256) and (j==0 or seq[j-1]!=v)]
    text=''.join(vocab[i] for i in ids).replace('▁',' ').strip()
    rms=np.sqrt(np.mean(pcm[:len(pcm)//320*320].reshape(-1,320)**2,axis=1))
    voiced=np.flatnonzero(rms>max(.003,np.percentile(rms,90)*.085))
    span=(voiced[-1]-voiced[0]+1)*.02 if len(voiced) else 0
    gaps=[int((d-1)*20) for d in np.diff(voiced) if d>=6]
    return dict(speaker=int(row['gender']),ref=row['text'],hyp=text,span=float(span),gaps=gaps,
                duration=len(pcm)/16000,sha=hashlib.sha256(audio).hexdigest())

for group in map(int,sys.argv[3:]):
    for i,path in enumerate(sys.argv[1:3]):
        target=Path(f'build/pairs-{group}-{i}.jsonl')
        if target.exists() and len(target.read_text().splitlines())==100:continue
        table=pq.ParquetFile(path).read_row_group(group)
        with target.open('w') as f:
            for row in table.to_pylist():
                print(json.dumps(extract(row),ensure_ascii=False),file=f,flush=True)
        print(group,i,table.num_rows,flush=True)
