"""Fold per-speaker FastPitch projection updates into the local ONNX encoder."""
import json,sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as NH

source=Path(sys.argv[1])
weights=json.loads(Path('tools/voice-delta.json').read_text())
model=onnx.load(source)
graph=model.graph
nodes=list(graph.node)
assert {'/Conv_14_output_0','/Conv_17_output_0'}<={n.output[0] for n in nodes},'Unexpected encoder graph'
del graph.node[:]
def add(op,inputs,out,**attrs):
    graph.node.append(H.make_node(op,inputs,[out],name=out,**attrs))
def const(name,values):
    graph.initializer.append(NH.from_array(np.asarray(values,dtype='float32'),name))
const('one',[1])
add('Cast',['speaker'],'male',to=onnx.TensorProto.FLOAT)
add('Sub',['one','male'],'female')
pitch=next(x for x in graph.input if x.name=='pitch')
pitch.type.tensor_type.shape.dim[0].dim_param='pitch_steps'
add('Sub',['pitch','one'],'pitch_offset')

def head_weights(speaker_name,label):
    if speaker_name in weights:
        w=np.array(weights[speaker_name][label],dtype=np.float32)
    elif speaker_name=='female' and label in weights:
        w=np.array(weights[label],dtype=np.float32)
    else:
        return None
    assert w.shape==(257,) and np.isfinite(w).all()
    return w if np.any(w) else None

for node in nodes:
    label={'/Conv_14_output_0':'duration','/Conv_17_output_0':'pitch'}.get(node.output[0])
    if label:
        dest=node.output[0]
        cur=label+'_base'
        node.output[0]=cur
        graph.node.append(node)
        active=[]
        for sp in ('female','male'):
            w=head_weights(sp,label)
            if w is None:continue
            tag=f'{label}_{sp}'
            const(tag+'_weight',w[:-1].reshape(1,256,1))
            const(tag+'_bias',w[-1:])
            add('Conv',[node.input[0],tag+'_weight',tag+'_bias'],tag+'_delta',kernel_shape=[1])
            add('Mul',[tag+'_delta',sp],tag+'_adjust')
            active.append(tag+'_adjust')
        if not active:
            node.output[0]=dest
        else:
            for idx,adj in enumerate(active):
                nxt=dest if idx==len(active)-1 else f'{label}_sum_{idx}'
                add('Add',[cur,adj],nxt)
                cur=nxt
    elif 'pitch' in node.input:
        assert node.op_type=='Mul'
        add('Add',[node.input[0],'pitch_offset'],node.output[0])
    else:graph.node.append(node)
onnx.checker.check_model(model)
onnx.save(model,'assets/encode.onnx')
