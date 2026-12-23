"""One final WavLM comparison. Both R003.9 heads, their calibrator and original alignment remain fixed."""
from encoder32 import *
import gc
from align_loss import consistency
from validation import metrics
from scale9 import apply
from pathlib import Path
torch.set_num_threads(2)
def average(a,b):
    return tuple((u.float()+v.float())*.5 for u,v in zip(a,b))
def scored(tops,inputs,v):
    w=form(inputs,v)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return average(tops[0](*w)[:5],tops[1](*w)[:5])
def supervise(out,h,ids,mask):
    i,loc,ptr,valid=ids
    sent,word,ph,o,events=out
    tg=h['y'][i];gold=h['word'][ptr];votes=h['votes'][loc]*mask[:,:,None]
    e=sent-tg
    error=(.42*e.square()+.58*(e.square()+.003).sqrt())*sent.new_tensor([1.,1.,.3,.23,.12])
    risk=F.binary_cross_entropy_with_logits(o,gold,reduction='none')
    wr=.68*(word-h['score'][ptr]).square()+.82*(risk*word.new_tensor([.7,1.6,1.1,.75,.7])).mean(2)
    wloss=(wr*valid*(1+.6*gold[:,:,1])).sum(1)/valid.sum(1).clamp_min(1)
    ploss=(-(ph.log_softmax(-1)*votes).sum(-1)*(1+1.5*votes[:,:,0])).sum(1)/votes.sum((1,2)).clamp_min(1)
    hard=F.binary_cross_entropy_with_logits(events,h['aux'][i],reduction='none').mean(1)
    wt=1.+.9*(-tg[:,0]-.55).clamp(0,2)
    return ((error.sum(1)+wloss+.9*ploss+.64*hard)*wt).mean()
@torch.no_grad()
def predict(d,items,net,reference,stage,paired=True):
    groups_eval=groups(d,items)
    outputs={}
    for ix in groups_eval:
        x,l,peaks,u,ids=tensors(d,ix)
        if paired:v=reference.paired(net,x,l,peaks,u)
        else:v=net(x,l,peaks)
        y=form(u,v)
        with torch.autocast('cuda',dtype=torch.float16):
            a,b=[m(*y) for m in stage]
        p=average(a[:5],b[:5])
        ph=(a[2].softmax(-1)+b[2].softmax(-1))*.5
        scores=dict(pred=(p[0].cpu().numpy()*q.YS+q.Y0).clip(0,100),
                    word=.5*sum((o[1].cpu().numpy()*20+80).clip(0,100) for o in [a,b]),
                    phones=ph.cpu().numpy(),ordinal=.5*sum(o[3].sigmoid().cpu().numpy() for o in [a,b]),
                    aux=.5*sum(o[4].sigmoid().cpu().numpy() for o in [a,b]))
        for k,r in scores.items():
            if k not in outputs:
                shape=(len(d['ids']),*r.shape[1:]) if k!='phones' else (len(d['ids']),max(d['n']),3)
                outputs[k]=np.zeros(shape,'float32')
            if k=='phones':outputs[k][ix,:r.shape[1]]=r
            else:outputs[k][ix]=r
    return {k:v[items] for k,v in outputs.items()}
def train(mode,k,d,v,h,ref,root):
    tr=np.flatnonzero(h['fold']!=k);te=np.flatnonzero(h['fold']==k)
    assert len(tr)==2000 and len(te)==500 and not set(h['sp'][tr])&set(h['sp'][te])
    rho=5.e-4 if mode=='lora' else 8.e-6
    seed=32410+105*k
    path=root/f'fold{k}.pt'
    fingerprint=sha(OUT/'encoder32.py')+sha(OUT/'train32.py')
    config=dict(mode=mode,fold=k,seed=seed,epochs=5,lr=rho,weights=SRC,code=fingerprint)
    if path.is_file() and path.with_suffix('.npz').exists():
        assert torch.load(path,map_location='cpu',weights_only=True)['config']==config
        return
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    m=LastFour(mode).cuda()
    stage=heads(k)
    pars=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(pars,lr=rho,weight_decay=.015,fused=True)
    parts=groups(d,tr,10)
    assert np.array_equal(d['length'],v['length'])
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,rho,epochs=5,steps_per_epoch=len(parts),pct_start=.10,div_factor=12)
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    ref.cached.clear()
    for epoch in range(5):
        losses=[]
        for step,j in enumerate(rng.permutation(len(parts))):
            ix=parts[j]
            # Alternate human supervision on the source and an existing nuisance
            # view. Regularize sensitivity against the original acoustic head only.
            data=d if (int(j)+epoch)%3!=1 else v
            x,l,loc,u,ids=tensors(data,ix)
            opt.zero_grad(set_to_none=True)
            layer=ref.paired(m,x,l,loc,u,key=(data['src'],int(j)),remember=True)
            out=scored(stage,u,layer)
            with torch.no_grad():
                ori=tuple(a.cuda() for a in q.batch(d,ix)[0])
                target=scored(stage,ori,ori[3][:,:,3:5].float())
            stability=consistency(target[:4],out[:4],u[5],ids[3],.0)
            loss=supervise(out,h,ids,u[5])+.65*stability.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
            opt.step();sched.step()
            losses.append(float(loss.detach()))
            if epoch==0 and step in (0,19):
                print(mode,k,'batch',step+1,'seconds',round(time.perf_counter()-start,1),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        print(mode,k,'epoch',epoch+1,'loss',round(np.mean(losses),5),'seconds',round(time.perf_counter()-start,1),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    del opt,sched
    ref.cached.clear()
    pred=predict(d,te,m,ref,stage)
    alt=predict(v,te,m,ref,stage)
    original=np.load(BASE/'e1/oof.npz')
    assert np.array_equal(original['ids'],d['ids']) and np.array_equal(original['fold'],h['fold'])
    target=(h['y'][te,0]*20+75).cpu().numpy()
    print(mode,k,'uncalibrated validation',round(np.abs(pred['pred'][:,0]-target).mean(),4),round(np.corrcoef(pred['pred'][:,0],target)[0,1],4),flush=True)
    tmp=path.with_suffix('.partial.pt')
    weights={n:w.detach().cpu() for n,w in m.named_parameters() if w.requires_grad}
    torch.save(dict(weights=weights,config=config),tmp);tmp.replace(path)
    q.safe_write(path.with_suffix('.npz'),ix=te,**pred,**{'alt_'+k:v for k,v in alt.items()})
def merge(root,d,h):
    out={}
    for k in range(5):
        with np.load(root/f'fold{k}.npz') as src:
            te=src['ix']
            assert np.array_equal(np.flatnonzero(h['fold']==k),te)
            for key in src.files:
                if key=='ix':continue
                v=src[key]
                if key not in out:out[key]=np.full((len(d['ids']),*v.shape[1:]),np.nan,'float32')
                out[key][te]=v
    assert all(np.isfinite(v).all() for v in out.values())
    q.safe_write(root/'oof.npz',**out,ids=d['ids'],fold=h['fold'])
def run(names):
    torch.cuda.set_per_process_memory_fraction(.68)
    d=load_data('train');v=load_data('voice')
    assert np.array_equal(d['ids'],v['ids'])
    h=q.labels(d)
    for key in ('y','word','votes','score','aux'):h[key]=h[key].cuda()
    ref=Difference()
    for mode in names:
        root=BASE/('w32_'+mode);root.mkdir(exist_ok=True)
        for k in range(5):
            train(mode,k,d,v,h,ref,root)
            gc.collect();torch.cuda.empty_cache()
        merge(root,d,h)
if __name__=='__main__':run(sys.argv[1:])
