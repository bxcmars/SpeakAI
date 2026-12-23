"""Final backbone comparison. R003.9 labels, score heads, CTC alignment and ASR stay separate."""
import data9 as q
from data9 import torch,BASE,OUT,sha,np,time,json,sys
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from functools import lru_cache
q.DEVICE='cpu'
SRC='fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d'
def load_data(part):
    d=q.load(part)
    p=BASE/f'wav32_{part}.npz'
    with np.load(p) as z:
        assert str(z['base'])==SRC and float(z['maximum_error'])<.15
        assert np.array_equal(z['ids'],d['ids']) and np.array_equal(z['n'],d['n'])
        d['seq']=torch.from_numpy(z['seq'])
        d['ix']=torch.from_numpy(z['ix'].astype('int64'))
        d['length']=z['lens']
        d['off']=d['length'].cumsum()-d['length']
    return d
def tensors(d,a):
    u,(i,pos,ptr,valid)=q.batch(d,a)
    lens=d['length'][a]
    x=torch.arange(int(max(lens)))
    frame=torch.from_numpy(d['off'][a])[:,None]+torch.minimum(x[None,:],torch.from_numpy(lens)[:,None]-1)
    sig=d['seq'][frame]
    return sig.cuda(),torch.as_tensor(lens,device='cuda'),d['ix'][pos].cuda(),tuple(t.cuda() for t in u),(i.cuda(),pos.cuda(),ptr.cuda(),valid.cuda())
@lru_cache(None)
def frozen():
    src=OUT/'external/wavlm-large'
    from transformers import WavLMConfig
    from transformers.models.wavlm.modeling_wavlm import WavLMEncoderLayerStableLayerNorm,WavLMAttention
    cfg=WavLMConfig.from_json_file(str(src/'config.json'))
    assert cfg.do_stable_layer_norm and cfg.num_hidden_layers==24 and cfg.num_attention_heads==16
    assert sha(src/'pytorch_model.bin')==SRC
    weight=torch.load(src/'pytorch_model.bin',map_location='cpu',weights_only=True)
    state=[]
    for idx in range(19,23):
        prefix=f'encoder.layers.{idx}.'
        state.append({key[len(prefix):]:v.clone() for key,v in weight.items() if key.startswith(prefix)})
    t=WavLMAttention(1024,16,num_buckets=cfg.num_buckets,max_distance=cfg.max_bucket_distance)
    with torch.no_grad():
        t.rel_attn_embed.weight.copy_(weight['encoder.layers.0.attention.rel_attn_embed.weight'])
        bias=t.compute_bias(1040,1040).contiguous()
    return cfg,WavLMEncoderLayerStableLayerNorm,state,bias
class LowRank(nn.Module):
    def __init__(self,w,rank=16):
        super().__init__()
        self.a=nn.Parameter(torch.empty(rank,w.shape[1]))
        self.b=nn.Parameter(torch.zeros(w.shape[0],rank))
        nn.init.kaiming_uniform_(self.a,a=np.sqrt(5.))
    def forward(self,w):
        with torch.autocast(w.device.type,enabled=False):
            return w+2*(self.b@self.a)
class LastFour(nn.Module):
    def __init__(self,mode):
        super().__init__()
        cfg,block,weights,bias=frozen()
        self.layers=nn.ModuleList()
        assert mode in ('lora','thaw')
        self.mode=mode
        for i,p in enumerate(weights):
            b=block(cfg,has_relative_position_bias=False)
            b.load_state_dict(p,strict=True)
            if mode=='lora':
                b.requires_grad_(False)
                for part in (b.attention.q_proj,b.attention.v_proj,b.attention.out_proj,b.feed_forward.output_dense):
                    parametrize.register_parametrization(part,'weight',LowRank(part.weight))
            self.layers.append(b)
        self.register_buffer('position',bias,persistent=False)
        # Evaluation mode disables attention dropout in both arms. Gradients remain enabled.
        self.eval()
    def forward(self,x,lens,peaks):
        x=x.to(torch.bfloat16)
        b,t,_=x.shape
        if t>self.position.shape[-1]:raise ValueError('recording exceeds stored attention support')
        pos=self.position[None,:,:t,:t].expand(b,-1,-1,-1).reshape(b*16,t,t)
        mask=torch.arange(t,device=x.device)[None,:]<lens[:,None]
        near=(peaks[:,:,None]+torch.arange(-2,3,device=x.device)).clamp_min(0)
        near=torch.minimum(near,lens[:,None,None]-1)
        select=torch.arange(b,device=x.device)[:,None,None]
        if b==1:mask=None
        vectors=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for j,layer in enumerate(self.layers):
                x=layer(x,attention_mask=mask,position_bias=pos,output_attentions=False)[0]
                if j in (0,3):
                    h=x[select,near].float().mean(2)
                    vectors.append(F.layer_norm(h,(1024,)))
        return torch.stack(vectors,2)
def heads(fold):
    c=json.loads((OUT/'cal9.json').read_text('utf8'))
    result=[]
    for family in ('e1','e2'):
        src=OUT/'runtime9/assets/heads'/f'{family}_{fold}.pt'
        assert sha(src)==c['assets'][src.name]
        s=torch.load(src,map_location='cpu',weights_only=True)
        assert s['fold']==fold
        m=q.PairHead(**s['config']);m.load_state_dict(s['weights'],strict=True)
        result.append(m.eval().cuda().requires_grad_(False))
    return result
def form(inputs,v):
    orig=inputs[3]
    new=torch.cat([orig[:,:,:3],v.to(orig.dtype),orig[:,:,5:]],2)
    return (*inputs[:3],new,*inputs[4:])

class Difference:
    """Identical minibatch and padding for the reference. Deployment still uses one entire recording."""
    def __init__(self):
        self.reference=LastFour('thaw').eval().requires_grad_(False).cuda()
        self.cached={}
    def paired(self,network,x,lens,loc,inputs,*,key=None,remember=False):
        if key is not None and key in self.cached:
            base=self.cached[key].cuda()
        else:
            with torch.no_grad():base=self.reference(x,lens,loc)
            if key is not None and remember:self.cached[key]=base.detach().cpu()
        now=network(x,lens,loc)
        return inputs[3][:,:,3:5].float()+(now-base)
def groups(data,rows,limit=10):
    rows=np.array(rows,dtype=np.int64)
    lens=data['length']
    order=rows[np.argsort(-lens[rows],kind='stable')]
    lo=0;out=[]
    while lo<len(rows):
        n=min(limit,max(1,2150//int(lens[order[lo]])))
        out.append(order[lo:lo+n]);lo+=n
    assert np.array_equal(np.sort(np.concatenate(out)),np.sort(rows))
    return out
