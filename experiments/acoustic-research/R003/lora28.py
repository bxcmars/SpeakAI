"""Local HuBERT upper-layer tuning. Only Q and V are adapted. No change to recognition or peak alignment."""
from data9 import BASE,OUT,sha,torch,np
from torch import nn
from torch.nn import functional as F
from extend22 import EvidenceHead
from safetensors import safe_open
BASE_SHA='e7d96d8777cd5f6061851a38eab4f42526d14ffbb71b30419791e6dc6b7c4042'
def indices(pos,length):
    z=pos[:,:,None]+torch.arange(-2,3,device=pos.device)
    return torch.minimum(z.clamp_min(0),length[:,None,None]-1)
class Delta(nn.Module):
    def __init__(self,r):
        super().__init__()
        self.inp=nn.Linear(768,r,bias=False)
        self.out=nn.Linear(r,768,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self,x):
        return 2*self.out(self.inp(x))
class Block(nn.Module):
    def __init__(self,source,layer,r):
        super().__init__()
        self.q=Delta(r);self.v=Delta(r)
        self.map={}
        prefix=f'hubert.encoder.layers.{layer}.'
        for part in ('attention.q_proj','attention.k_proj','attention.v_proj','attention.out_proj',
                     'layer_norm','feed_forward.intermediate_dense','feed_forward.output_dense','final_layer_norm'):
            k=part.split('.')[-1]
            for postfix in ('weight','bias'):
                w=source.get_tensor(prefix+part+'.'+postfix).float()
                self.register_buffer(k+'_'+postfix,w,persistent=False)
    def forward(self,x,valid):
        def lin(x,n):
            return F.linear(x,getattr(self,n+'_weight'),getattr(self,n+'_bias'))
        def norm(x,n):
            return F.layer_norm(x.float(),(768,),getattr(self,n+'_weight'),getattr(self,n+'_bias'),1.e-5)
        def split(x):return x.view(*x.shape[:2],12,64).transpose(1,2)
        q=split(lin(x,'q_proj')+self.q(x))
        k=split(lin(x,'k_proj'))
        v=split(lin(x,'v_proj')+self.v(x))
        out=F.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:],dropout_p=0.)
        y=out.transpose(1,2).contiguous().flatten(2)
        x=norm(x.float()+lin(y,'out_proj'),'layer_norm')
        y=lin(F.gelu(lin(x,'intermediate_dense')),'output_dense')
        return norm(x+y,'final_layer_norm')
class Top(nn.Module):
    def __init__(self,r=8,src=None):
        super().__init__()
        if src is None:src=OUT/'external/hubert-base-phoneme-en/model.safetensors'
        if sha(src)!=BASE_SHA:raise ValueError('unexpected encoder source')
        with safe_open(str(src),framework='pt',device='cpu') as f:
            self.blocks=nn.ModuleList([Block(f,layer,r) for layer in (10,11)])
    def forward(self,x,length,pos):
        valid=torch.arange(x.shape[1],device=x.device)[None,:]<length[:,None]
        for b in self.blocks:x=b(x,valid)
        ix=indices(pos,length)
        y=x[torch.arange(len(x),device=x.device)[:,None,None],ix].float()
        return y.mean(2)
def recombine(top,chunks,restore):
    # Reorder back to the fixed speaker groups before taking any loss.
    return torch.cat([top(x,n,p) for x,n,p in chunks],0).index_select(0,restore)
class Tuned(EvidenceHead):
    def add_adapter(self):
        self.top=Top()
        return self
    def forward(self,tar,wi,num,ctx,x,mask,zipcode,margins,chunks,restore):
        v=recombine(self.top,chunks,restore)
        left=ctx[:,:,:6]
        ctx=torch.cat([left,F.pad(v.to(ctx.dtype),(0,256))[:,:,None]],2)
        return super().forward(tar,wi,num,ctx,x,mask,zipcode,margins)
