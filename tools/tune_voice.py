"""Per-speaker regularized fine-tuning of FastPitch's duration and pitch projections."""
from pathlib import Path
import json, sys
import numpy as np
from scipy.special import softmax

folder=Path('build/tuning')

def pitch_rows_eval(d,p,g,hz,speaker):
    d=np.maximum(d,1)
    pos=(np.cumsum(d)-d/2)/d.sum()
    centers=np.linspace(.1,.9,6)
    window=softmax(-.5*((pos[None]-centers[:,None])/.085)**2,axis=1)
    times=np.linspace(0,1,len(hz))
    for center,w in zip(centers,window):
        voiced=hz[(abs(times-center)<.095)&np.isfinite(hz)]
        if len(voiced)>=5:
            yield int(speaker),w@g,float(w@p),float(np.median(voiced))

def update(X,y,lambda_,scale):
    # Huber-like iteratively reweighted ridge, anchored to pretrained weights.
    X=np.column_stack((X.astype(np.float64),np.ones(len(y),np.float64)))
    y=y.astype(np.float64)
    delta=np.zeros(X.shape[1],np.float64)
    reg=lambda_*np.eye(X.shape[1],dtype=np.float64)
    for _ in range(10):
        weights=1/np.sqrt(1+((X@delta-y)/scale)**2)
        xt=X.T*weights
        delta=np.linalg.solve(xt@X+reg,xt@y)
    return delta.astype(np.float32)

def seconds(d):
    return np.rint(np.clip(d,1,75)).sum()*256/22050

def eval_speaker(eval_npz,speaker,dur_w,pitch_w,cal):
    mp,mh,ratio=cal
    target=lambda hz:mp+(hz-mh)*ratio
    sp=eval_npz['speaker']
    idx=np.flatnonzero(sp==speaker)
    dur_err=[];pitch_err=[]
    for k in idx:
        d=eval_npz['d'][k];p=eval_npz['p'][k];h=eval_npz['h'][k];g=eval_npz['g'][k];hz=eval_npz['hz'][k];span=float(eval_npz['span'][k])
        adj=np.expm1(np.log1p(d)+h@dur_w[:-1]+dur_w[-1])
        dur_err.append([abs(seconds(d)-span),abs(seconds(adj)-span)])
        for _,x,pv,hv in pitch_rows_eval(d,p,g,hz,speaker):
            delta=float(x@pitch_w[:-1]+pitch_w[-1])
            pitch_err.append([abs(target(hv)-pv)/ratio,abs(target(hv)-(pv+delta))/ratio])
    return np.mean(dur_err,0),np.mean(pitch_err,0),len(idx),len(pitch_err)

def main():
    tr=np.load(folder/'train-all.npz')
    te=np.load(folder/'eval-test.npz',allow_pickle=True)
    au=np.load(folder/'eval-audit.npz',allow_pickle=True)
    names={0:'female',1:'male'}
    out={}
    for speaker in (0,1):
        mask=tr['speaker']==speaker
        X_dur=tr['dur_feat'][mask]
        y_dur=np.log(tr['span'][mask]/tr['d_sec'][mask])
        pmask=tr['pw_speaker']==speaker
        X_p=tr['pw_g'][pmask];p_base=tr['pw_p'][pmask];hz_ref=tr['pw_hz'][pmask]
        cal=(float(np.median(p_base)),float(np.median(hz_ref)),float(np.std(p_base)/np.std(hz_ref)))
        y_p=(cal[0]+(hz_ref-cal[1])*cal[2])-p_base

        # Select regularization strength on held-out selection split (te) only.
        best_dur=np.zeros(257,np.float32);best_dur_mae=float('inf');best_dur_lam=None
        for lam in (10,25,50,100,250,500,1000,2000,4000,8000):
            w=update(X_dur,y_dur,lam,.07)
            d_err,_,_,_=eval_speaker(te,speaker,w,np.zeros(257,np.float32),cal)
            if d_err[1]<best_dur_mae:best_dur_mae=d_err[1];best_dur=w;best_dur_lam=lam
        base_dur_mae=eval_speaker(te,speaker,np.zeros(257,np.float32),np.zeros(257,np.float32),cal)[0][0]
        if best_dur_mae>=base_dur_mae:best_dur=np.zeros(257,np.float32);best_dur_lam='disabled'

        best_p=np.zeros(257,np.float32);best_p_mae=float('inf');best_p_lam=None
        for lam in (25,50,100,250,500,1000,2000,4000,8000,16000):
            w=update(X_p,y_p,lam,.22)
            _,p_err,_,_=eval_speaker(te,speaker,best_dur,w,cal)
            if p_err[1]<best_p_mae:best_p_mae=p_err[1];best_p=w;best_p_lam=lam
        base_p_mae=eval_speaker(te,speaker,best_dur,np.zeros(257,np.float32),cal)[1][0]
        if best_p_mae>=base_p_mae:best_p=np.zeros(257,np.float32);best_p_lam='disabled'

        te_d,te_p,te_n,te_pw=eval_speaker(te,speaker,best_dur,best_p,cal)
        au_d,au_p,au_n,au_pw=eval_speaker(au,speaker,best_dur,best_p,cal)
        print(f'{names[speaker]} train_clips={mask.sum()} train_pitch_win={pmask.sum()} lam=(dur:{best_dur_lam}, pitch:{best_p_lam})')
        print(f'  selection ({te_n} clips, {te_pw} win): dur {te_d[0]*1000:.1f} -> {te_d[1]*1000:.1f} ms | pitch {te_p[0]:.2f} -> {te_p[1]:.2f} Hz')
        print(f'  audit     ({au_n} clips, {au_pw} win): dur {au_d[0]*1000:.1f} -> {au_d[1]*1000:.1f} ms | pitch {au_p[0]:.2f} -> {au_p[1]:.2f} Hz')
        out[names[speaker]]=dict(duration=best_dur.tolist(),pitch=best_p.tolist())
    if '--audit' in sys.argv:return
    Path('tools/voice-delta.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
