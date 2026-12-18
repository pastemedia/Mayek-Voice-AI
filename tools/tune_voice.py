"""Regularized fine-tuning of FastPitch's two final convolution projections."""
from pathlib import Path
import json, sys
import numpy as np
from scipy.special import softmax

folder=Path('build/tuning')
def load(split):
    return [dict(np.load(f)) for f in sorted(folder.glob(split+'-*.npz'))]

def pitch_rows(row):
    # Match smooth relative-time windows, without claiming phoneme-level alignments.
    d=np.maximum(row['d'],1)
    pos=(np.cumsum(d)-d/2)/d.sum()
    hz=row['hz']
    centers=np.linspace(.1,.9,6)
    window=softmax(-.5*((pos[None]-centers[:,None])/.085)**2,axis=1)
    times=np.linspace(0,1,len(hz))
    for center,w in zip(centers,window):
        voiced=hz[(abs(times-center)<.095)&np.isfinite(hz)]
        if len(voiced)>=5:
            yield int(row['speaker']),w@row['g'],w@row['p'],np.median(voiced)

def update(X,y,lambda_,scale):
    # Huber-like iteratively reweighted ridge, anchored to pretrained weights.
    X=np.column_stack((X,np.ones(len(y))))
    delta=np.zeros(X.shape[1])
    for _ in range(8):
        weights=1/np.sqrt(1+((X@delta-y)/scale)**2)
        xt=X.T*weights
        delta=np.linalg.solve(xt@X+lambda_*np.eye(X.shape[1]),xt@y)
    return delta

def duration_features(rows):
    # Linearization of log(sum(exp(log_duration)-1)) w.r.t. the output layer.
    return np.stack([((r['d']+1)@r['h'])/np.maximum(1,r['d']).sum() for r in rows])
def seconds(d):
    return np.rint(np.clip(d,1,75)).sum()*256/22050

def main():
    train=load('train')
    audit='--audit' in sys.argv
    test=load('audit' if audit else 'test')
    assert len(train)==500 and len(test)==(200 if audit else 100)
    assert not {str(r['text']) for r in train}&{str(r['text']) for r in test}
    timing_target=np.array([np.log(r['span']/seconds(r['d'])) for r in train])
    duration=update(duration_features(train),timing_target,500,.07)
    pitch_data=[p for r in train for p in pitch_rows(r)]
    calibration=[]
    for speaker in (0,1):
        z=np.array([(p,hz) for s,_,p,hz in pitch_data if s==speaker])
        calibration.append((np.median(z[:,0]),np.median(z[:,1]),np.std(z[:,0])/np.std(z[:,1])))
    def target(s,hz):
        mp,mh,ratio=calibration[s]
        return mp+(hz-mh)*ratio
    pitch=update(np.array([x for _,x,_,_ in pitch_data]),
                 np.array([target(s,hz)-p for s,_,p,hz in pitch_data]),1800,.22)
    for speaker in (0,1):
        rows=[r for r in test if r['speaker']==speaker]
        errors=[]
        for r in rows:
            d=r['d']
            adjusted=np.expm1(np.log1p(d)+r['h']@duration[:-1]+duration[-1])
            errors.append([abs(seconds(v)-r['span']) for v in (d,adjusted)])
        pitch_error=[]
        for s,x,p,hz in (p for r in rows for p in pitch_rows(r)):
            delta=(x@pitch[:-1]+pitch[-1])
            pitch_error.append([abs(target(s,hz)-v)/calibration[s][2] for v in (p,p+delta)])
        print('speaker',speaker,len(rows),'duration MAE seconds',np.mean(errors,0),
              'pitch windows',len(pitch_error),'pitch proxy MAE Hz',np.mean(pitch_error,0))
    print('training windows',len(pitch_data),'calibration',calibration)
    if audit:return
    Path('tools/voice-delta.json').write_text(json.dumps(dict(duration=duration.tolist(),pitch=pitch.tolist()),indent=2)+'\n')
if __name__=='__main__':main()
