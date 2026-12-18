"""Lower quantized convolution to portable operators while retaining INT8 storage."""
import onnx
from onnx import helper, TensorProto
m=onnx.load('build/model.int8.onnx')
nodes=[]
for n in m.graph.node:
    if n.op_type!='ConvInteger':
        nodes.append(n)
        continue
    args=[]
    for i in range(2):
        x=n.name+str(i)
        for index in (i,i+2):
            nodes.append(helper.make_node('Cast',[n.input[index]],[x+str(index)],to=TensorProto.FLOAT))
        nodes.append(helper.make_node('Sub',[x+str(i),x+str(i+2)],[x]))
        args.append(x)
    n.op_type='Conv'
    n.input[:]=args
    nodes.append(n)
del m.graph.node[:]
m.graph.node.extend(nodes)
onnx.checker.check_model(m)
onnx.save(m,'assets/recognizer.onnx')
