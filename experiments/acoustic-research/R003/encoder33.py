"""Transfer last XEUS e-Branchformer via low-rank residuals, retaining R003.9 as exact zero target."""
from encoder32 import q,torch,BASE,OUT,sha,np,time,json,sys,nn,F,parametrize,LowRank,tensors,heads,groups,lru_cache
from frames33 import build,SOURCE
import copy
def features(part):
    d=q.load(part)
    with np.load(BASE/f'xeus33_{part}.npz') as z:
        assert str(z['base'])==SOURCE and np.array_equal(z['ids'],d['ids']) and np.array_equal(z['n'],d['n'])
        d['seq']=torch.from_numpy(z['seq'])
        d['ix']=torch.from_numpy(z['ix'].astype('int64'))
        d['length']=z['lens']
        d['off']=d['length'].cumsum()-d['length']
    return d
@lru_cache(None)
def pretrained():
    net=build()
    return net.encoder.encoders[-1],net.encoder.after_norm,net.ctc.ctc_lo
class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer,self.norm,self.ctc=copy.deepcopy(pretrained())
        b=self.layer
        for m in [b.attn.linear_q,b.attn.linear_v,b.attn.linear_out,b.merge_proj,b.cgmlp.channel_proj2,b.feed_forward.w_2]:
            parametrize.register_parametrization(m,'weight',LowRank(m.weight))
        self.bridge=nn.Sequential(nn.Linear(1024+428,128),nn.GELU(),nn.Linear(128,768,bias=False))
        nn.init.zeros_(self.bridge[-1].weight)
        self.eval()
    def forward(self,x,l,peaks,u):
        keep=(torch.arange(x.size(1),device=x.device)[None,None,:]<l[:,None,None])
        def boundary(_,args):
            return (args[0]*keep,)
        handles=[m.register_forward_pre_hook(boundary) for m in self.layer.modules() if isinstance(m,nn.Conv1d) and m.kernel_size[0]>1]
        assert len(handles)==2
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                v=self.norm(self.layer(x,keep)[0])
                logits=self.ctc(v)
        finally:
            for h in handles:h.remove()
        ix=peaks[:,:,None]+torch.arange(-3,4,device=x.device)[None,None,:]
        ix=torch.minimum(ix.clamp_min(0),l[:,None,None]-1)
        r=torch.arange(len(peaks),device=x.device)[:,None,None]
        hidden=v[r,ix].float().mean(2)
        # Keep blank probability. Sharp and broad phonetic evidence are both useful.
        posterior=torch.softmax(logits[r,ix].float()*.65,-1).amax(2)
        projected=torch.cat([F.layer_norm(a,(a.size(-1),)) for a in (hidden,posterior)],-1)
        residual=self.bridge(projected)*u[5][:,:,None]
        orig=u[3]
        tail=orig[:,:,5:,:768].float()+residual[:,:,None,:]
        ctx=torch.cat([orig[:,:,:5],torch.cat([tail.to(orig.dtype),orig[:,:,5:,768:]],-1)],2)
        return (*u[:3],ctx,*u[4:]),residual
def params(net):
    return {name:v for name,v in net.named_parameters() if v.requires_grad}
