"""Exercise the shipping models over the normalized regression set."""
import json, numpy as np, onnxruntime as ort
from pathlib import Path
cfg=ort.SessionOptions()
cfg.intra_op_num_threads=4
def net(name):
    return ort.InferenceSession('assets/'+name+'.onnx',cfg,providers=['CPUExecutionProvider'])
encode,decode,vocoder=map(net,['encode','decode','vocoder'])
vocab=json.loads(Path('assets/tokens.json').read_text())
seconds=0
samples=json.loads(Path('build/samples.json').read_text())
for i,line in enumerate(samples):
    tokens=np.array([[vocab[c] for c in line]],np.int32)
    x,d=encode.run(None,dict(tokens=tokens,speaker=np.array([i%2],np.int32),pitch=np.ones(1,np.float32)))
    frames=np.repeat(x,np.clip(np.rint(d).astype(int),1,75).flatten(),axis=1)
    mel,=decode.run(None,dict(frames=frames))
    audio,=vocoder.run(None,dict(mel=mel))
    assert audio.size==frames.shape[1]*256 and np.isfinite(audio).all() and np.max(abs(audio))>.001,line
    seconds+=audio.size/22050
    if i%10==0:print(i+1,round(seconds,2),flush=True)
print('Passed',len(samples),'utterances',round(seconds,2),'seconds')
