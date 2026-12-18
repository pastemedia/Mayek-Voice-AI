"""Fold the selected FastPitch projection updates into the local ONNX encoder."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as NH

source=Path(sys.argv[1])
assert hashlib.sha256(source.read_bytes()).hexdigest()=='378f38f2f45ede91b69bfeaf6da7ec5928993dbef50172170ac0cc891c76c228'
weights=json.loads(Path('tools/voice-delta.json').read_text())
model=onnx.load(source)
graph=model.graph
nodes=list(graph.node)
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
for node in nodes:
    label={'/Conv_14_output_0':'duration','/Conv_17_output_0':'pitch'}.get(node.output[0])
    if label:
        # Keep the male voice on the pretrained heads. The shared stack runs once.
        dest=node.output[0]
        node.output[0]=label+'_base'
        graph.node.append(node)
        w=np.array(weights[label],dtype=np.float32)
        assert w.shape==(257,) and np.isfinite(w).all()
        const(label+'_weight',w[:-1].reshape(1,256,1))
        const(label+'_bias',w[-1:])
        add('Conv',[node.input[0],label+'_weight',label+'_bias'],label+'_delta',kernel_shape=[1])
        add('Mul',[label+'_delta','female'],label+'_adjust')
        add('Add',[node.output[0],label+'_adjust'],dest)
    elif 'pitch' in node.input:
        assert node.op_type=='Mul'
        add('Add',[node.input[0],'pitch_offset'],node.output[0])
    else:graph.node.append(node)
onnx.checker.check_model(model)
onnx.save(model,'assets/encode.onnx')
