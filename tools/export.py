"""Convert upstream CPU weights to dynamic ONNX graphs. Run from mayek-voice."""
import json, sys, math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn

out=Path("assets")
out.mkdir(exist_ok=True)
torch.set_grad_enabled(False)

def export(net,name,inputs,outputs,dynamic):
    kw=dict(input_names=list(inputs),output_names=outputs,opset_version=17,
            dynamic_axes={key:{axis:'n_'+key} for key,axis in dynamic.items()})
    import inspect
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters:kw['dynamo']=False
    torch.onnx.export(net.eval(),tuple(inputs.values()),str(out/(name+'.onnx')),**kw)

def clone(folder):
    if not hasattr(torch.jit,'script'):torch.jit.script=lambda fn:fn
    from openvoice.models import SynthesizerTrn
    m=SynthesizerTrn(0,513,n_speakers=0,**json.loads((folder/'config.json').read_text())['model'])
    data=torch.load(folder/'checkpoint.pth',map_location='cpu',weights_only=True)
    print(m.load_state_dict(data['model'],strict=True))
    m.eval()
    for layer in m.modules():
        if hasattr(layer,'weight_g'):
            nn.utils.remove_weight_norm(layer)
    class Convert(nn.Module):
        def __init__(self):
            super().__init__()
            self.m=m
        def forward(self,spec,source,target):
            return self.m.voice_conversion(spec,torch._shape_as_tensor(spec)[2:3],source,target,tau=0.3)[0]
    spec=torch.rand(1,513,96)
    export(m.ref_enc,'reference',{'frames':spec.transpose(1,2)},['embedding'],{'frames':1})
    export(Convert(),'convert',{'spec':spec,'source':torch.randn(1,256,1),'target':torch.randn(1,256,1)},['audio'],{'spec':2,'audio':2})

def acoustic(folder):
    data=torch.load(folder/'fastpitch/best_model.pth',map_location='cpu',weights_only=True)
    cfg=data['config']['characters']
    symbols=['<PAD>',*cfg['punctuations'],*cfg['characters'],'<BLNK>']
    w=data['model']
    assert len(symbols)==len(w['emb.weight'])
    (out/'tokens.json').write_text(json.dumps({v:i for i,v in enumerate(symbols)},ensure_ascii=False))
    def conv(x,p):
        weight=w[p+'.weight']
        return F.conv1d(x,weight,w[p+'.bias'],padding=int(weight.shape[-1])//2)
    def stack(x,prefix):
        for i in range(6):
            p=f'{prefix}.fft_layers.{i}.'
            a=p+'self_attn.'
            q,k,v=F.linear(x,w[a+'in_proj_weight'],w[a+'in_proj_bias']).chunk(3,-1)
            z=F.softmax((q/math.sqrt(512))@k.transpose(1,2),-1)@v
            z=F.linear(z,w[a+'out_proj.weight'],w[a+'out_proj.bias'])
            x=F.layer_norm(x+z+z,(512,),w[p+'norm1.weight'],w[p+'norm1.bias'])
            z=conv(F.relu(conv(x.transpose(1,2),p+'conv1')),p+'conv2')
            x=F.layer_norm(x+z.transpose(1,2),(512,),w[p+'norm2.weight'],w[p+'norm2.bias'])
        return x
    def predict(x,p):
        for i in ['1','2']:
            x=F.relu(conv(x,p+'.conv_'+i))
            a=p+'.norm_'+i
            x=F.layer_norm(x.transpose(1,2),(256,),w[a+'.gamma'].flatten(),w[a+'.beta'].flatten(),1e-4).transpose(1,2)
        return conv(x,p+'.proj')
    class Encode(nn.Module):
        def forward(self,tokens,speaker,pitch):
            x=stack(F.embedding(tokens,w['emb.weight']),'encoder.encoder').transpose(1,2)
            x=x+F.embedding(speaker,w['emb_g.weight']).unsqueeze(-1)
            dur=torch.exp(predict(x,'duration_predictor'))-1
            return (x+conv(predict(x,'pitch_predictor')*pitch,'pitch_emb')).transpose(1,2),dur
    class Decode(nn.Module):
        def forward(self,frames):
            x=frames*math.sqrt(512)+w['pos_encoder.pe'][:,:,:frames.shape[1]].transpose(1,2)
            x=stack(x,'decoder.decoder.transformer_block')
            return conv(x.transpose(1,2),'decoder.decoder.postnet')
    export(Encode(),'encode',dict(tokens=torch.tensor([[4,5,6,7]],dtype=torch.int32),speaker=torch.tensor([0],dtype=torch.int32),pitch=torch.ones(1)),['features','duration'],dict(tokens=1,features=1,duration=2))
    export(Decode(),'decode',dict(frames=torch.randn(1,100,512)),['mel'],dict(frames=1,mel=2))

def vocoder(folder):
    data=torch.load(folder/'hifigan/best_model.pth',map_location='cpu',weights_only=True)
    w={k.removeprefix('model_g.'):v for k,v in data['model'].items()}
    print(list(w)[:10])
    def conv(x,p,d=1,s=1):
        b=w.get(p+'.bias')
        if p+'.weight_g' in w:
            a=torch._weight_norm(w[p+'.weight_v'],w[p+'.weight_g'],0)
        else:
            a=w[p+'.weight']
        if s>1:
            return F.conv_transpose1d(x,a,b,stride=s,padding=(int(a.shape[2])-s)//2)
        return F.conv1d(x,a,b,padding=d*(int(a.shape[2])-1)//2,dilation=d)
    class Vocoder(nn.Module):
        def forward(self,mel):
            x=conv(F.pad(mel,(5,5),mode='replicate'),'conv_pre')
            for i,s in enumerate([8,8,2,2]):
                x=conv(F.leaky_relu(x,.1),f'ups.{i}',s=s)
                ys=[]
                for j in range(3):
                    y=x
                    p=f'resblocks.{i*3+j}.'
                    for k,d in enumerate([1,3,5]):
                        z=conv(F.leaky_relu(y,.1),p+f'convs1.{k}',d)
                        y=y+conv(F.leaky_relu(z,.1),p+f'convs2.{k}')
                    ys.append(y)
                x=sum(ys)/3
            return torch.tanh(conv(F.leaky_relu(x),'conv_post'))[:,:,1280:-1280]
    export(Vocoder(),'vocoder',dict(mel=torch.randn(1,80,100)),['audio'],dict(mel=2,audio=2))

if __name__=='__main__':
    {'clone':clone,'acoustic':acoustic,'vocoder':vocoder}[sys.argv[1]](Path(sys.argv[2]))
