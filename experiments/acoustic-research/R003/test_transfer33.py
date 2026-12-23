"""Check that the branch is neutral at step zero and actually trains the last block."""
from encoder33 import *
from train32 import average,supervise
def run():
    torch.manual_seed(3300)
    d=q.load('train')
    h=q.labels(d)
    for key in ('y','word','votes','score','aux'):h[key]=h[key].cuda()
    with np.load(BASE/'hidden28_train.npz') as z:
        d['ix']=torch.from_numpy(z['ix'].astype('int64'))
        d['length']=z['lens']
        d['off']=d['length'].cumsum()-d['length']
    seq=np.concatenate([np.load(BASE/f'xeus33_train/{i}.npz')['seq'] for i in range(4)])
    d['seq']=torch.from_numpy(seq)
    stage=heads(0);m=Transfer().cuda();p=params(m)
    x,l,peaks,u,ids=tensors(d,np.arange(4))
    print('training',sum(v.numel() for v in p.values()),'of',sum(v.numel() for v in m.parameters()),flush=True)
    opt=torch.optim.AdamW(list(p.values()),lr=.0005)
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        v,r=m(x,l,peaks,u)
        if i==0:assert torch.equal(v[3],u[3]) and torch.count_nonzero(r)==0
        with torch.autocast('cuda',dtype=torch.bfloat16):a,b=[t(*v) for t in stage]
        loss=supervise(average(a[:5],b[:5]),h,ids,u[5])
        loss.backward()
        grads={n:float(t.grad.norm()) for n,t in p.items()}
        assert all(np.isfinite(v) for v in grads.values())
        if i==1:assert min(v for n,v in grads.items() if n.endswith('.b'))>0
        print(i,float(loss.detach()),'delta',float(r.detach().abs().max()),'LoRA gradient sum',sum(v for n,v in grads.items() if n.endswith('.b')),flush=True)
        opt.step()
    assert not any(t.grad is not None for s in stage for t in s.parameters())
if __name__=='__main__':run()
