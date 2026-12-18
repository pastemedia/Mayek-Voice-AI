"""Check actual ONNX projections and emit timing cases for the UI regression test."""
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort

root=Path('build/tuning')
weights=json.loads(Path('tools/voice-delta.json').read_text())
tokens=json.loads(Path('assets/tokens.json').read_text())
m=onnx.load('assets/encode.onnx')
m.graph.output.append(onnx.helper.make_tensor_value_info('/Mul_18_output_0',1,[1,1,None]))
cfg=ort.SessionOptions()
cfg.intra_op_num_threads=1
session=ort.InferenceSession(m.SerializeToString(),cfg,providers=['CPUExecutionProvider'])
records=[]
for file in sorted(root.glob('audit-*.npz')):
    with np.load(file) as row:
        speaker=int(row['speaker'])
        line=str(row['text'])
        ids=np.array([[tokens[c] for c in line]],dtype=np.int32)
        inputs=dict(tokens=ids,speaker=np.array([speaker],np.int32))
        curve=np.linspace(.85,1.15,len(line),dtype='f')
        features,d,p=session.run(None,dict(**inputs,pitch=curve))
        assert np.isfinite(features).all()
        ref_d=row['d']
        ref_p=row['p']
        sp_name='female' if speaker==0 else 'male'
        sp_w=weights.get(sp_name) if sp_name in weights else (weights if speaker==0 else None)
        if sp_w:
            w=np.array(sp_w['duration'])
            if np.any(w):ref_d=np.expm1(np.log1p(ref_d)+row['h']@w[:-1]+w[-1])
            w=np.array(sp_w['pitch'])
            if np.any(w):ref_p=ref_p+row['g']@w[:-1]+w[-1]
        np.testing.assert_allclose(d.ravel(),ref_d,rtol=1e-4,atol=1e-4)
        np.testing.assert_allclose(p.ravel(),ref_p+curve-1,rtol=1e-4,atol=1e-4)
        records.append(dict(old=row['d'].tolist(),new=d.ravel().tolist(),speaker=speaker,line=line,span=float(row['span'])))
assert len(records)==200
(root/'timings.json').write_text(json.dumps(records))
print('Verified 200 encoder outputs, both voices and variable pitch input.')
