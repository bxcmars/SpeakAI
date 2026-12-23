"""Single, pre-declared five-fold phonetic transfer. No domain labels are loaded outside training."""
from encoder33 import *
from train32 import average,supervise,consistency,merge
from project32 import score
import gc
folder=BASE/'px33'
def config(k):
    code=[sha(OUT/s) for s in ('encoder33.py','train33.py','train32.py','frames33.py','encoder32.py')]
    return dict(seed=32410+105*k,fold=k,lr=.0005,epochs=5,source=SOURCE,code=code,
                cal=sha(OUT/'cal9.json'))
def old(stage,u):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return average(stage[0](*u)[:5],stage[1](*u)[:5])
@torch.no_grad()
def infer(m,stage,d,idx):
    output={}
    for ix in groups(d,idx,limit=14):
        x,l,peak,u,_=tensors(d,ix)
        v,_=m(x,l,peak,u)
        for key,t in score(stage,v).items():
            if key not in output:
                shape=(len(d['ids']),*t.shape[1:]) if key!='phones' else (len(d['ids']),max(d['n']),3)
                output[key]=np.zeros(shape,np.float32)
            if key=='phones':output[key][ix,:t.shape[1]]=t
            else:output[key][ix]=t
    assert all(np.isfinite(v).all() for v in output.values())
    return {k:v[idx] for k,v in output.items()}
def train(k,d,v,h):
    tr=np.flatnonzero(h['fold']!=k);te=np.flatnonzero(h['fold']==k)
    assert len(tr)==2000 and len(te)==500 and not set(h['sp'][tr])&set(h['sp'][te])
    assert np.array_equal(d['ids'],v['ids']) and np.array_equal(d['length'],v['length'])
    spec=config(k);seed=spec['seed'];rho=spec['lr'];epochs=spec['epochs']
    path=folder/f'fold{k}.pt'
    if path.exists() and path.with_suffix('.npz').exists():
        assert torch.load(path,map_location='cpu',weights_only=True)['config']==spec
        return
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    stage=heads(k);m=Transfer().cuda()
    ps=list(params(m).values())
    assert sum(t.numel() for t in ps)==562816
    opt=torch.optim.AdamW(ps,lr=rho,weight_decay=.015,fused=True)
    parts=groups(d,tr,10)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,rho,epochs=epochs,steps_per_epoch=len(parts),pct_start=.1,div_factor=12)
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for epoch in range(epochs):
        losses=[]
        for j in rng.permutation(len(parts)):
            ix=parts[j]
            data=d if (int(j)+epoch)%3!=1 else v
            x,l,peaks,u,ids=tensors(data,ix)
            opt.zero_grad(set_to_none=True)
            adapted,r=m(x,l,peaks,u)
            y=old(stage,adapted)
            with torch.no_grad():
                ori=u if data is d else tuple(t.cuda() for t in q.batch(d,ix)[0])
                target=old(stage,ori)
            stable=consistency(target[:4],y[:4],u[5],ids[3],.0)
            loss=supervise(y,h,ids,u[5])+.65*stable.mean()+.03*r.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
            opt.step();sched.step()
            losses.append(float(loss.detach()))
        print(k,'epoch',epoch+1,'loss',round(np.mean(losses),5),'elapsed',round(time.perf_counter()-start,1),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    assert not any(t.grad is not None for s in stage for t in s.parameters())
    active=params(m)
    assert all(torch.isfinite(t).all() and t.norm()>0 for t in active.values())
    pred=infer(m,stage,d,te);alt=infer(m,stage,v,te)
    tmp=path.with_suffix('.partial.pt')
    torch.save(dict(config=spec,weights={n:w.detach().cpu() for n,w in active.items()}),tmp);tmp.replace(path)
    q.safe_write(path.with_suffix('.npz'),ix=te,**pred,**{'alt_'+name:w for name,w in alt.items()})
    target=(h['y'][te,0]*20+75).cpu().numpy()
    print('held speakers',k,'uncalibrated',round(np.abs(pred['pred'][:,0]-target).mean(),4),round(np.corrcoef(pred['pred'][:,0],target)[0,1],5),flush=True)
def learn():
    folder.mkdir(exist_ok=True)
    d=features('train');v=features('voice')
    h=q.labels(d)
    for key in ('y','word','votes','score','aux'):h[key]=h[key].cuda()
    for k in range(5):
        train(k,d,v,h)
        gc.collect();torch.cuda.empty_cache()
    merge(folder,d,h)
def restore(k):
    obj=torch.load(folder/f'fold{k}.pt',map_location='cpu',weights_only=True)
    assert obj['config']==config(k)
    m=Transfer()
    w=params(m)
    assert w.keys()==obj['weights'].keys()
    with torch.no_grad():
        for n,v in w.items():v.copy_(obj['weights'][n])
    return m.eval().cuda().requires_grad_(False)
def project(part):
    d=features(part);tic=time.perf_counter()
    values=[];hashes=[]
    for k in range(5):
        out=folder/f'{part}_{k}.npz';source=sha(folder/f'fold{k}.pt')
        if not out.is_file():
            model=restore(k)
            pred=infer(model,heads(k),d,np.arange(len(d['ids'])))
            q.safe_write(out,ids=d['ids'],source=source,**pred)
            del model
        z=dict(np.load(out))
        assert np.array_equal(z.pop('ids'),d['ids']) and z.pop('source')==source
        values.append(z);hashes.append(source)
        print(part,k,round(time.perf_counter()-tic,1),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        gc.collect();torch.cuda.empty_cache()
    q.safe_write(folder/f'{part}.npz',ids=d['ids'],sources=hashes,**{key:np.mean([a[key] for a in values],0,dtype=float) for key in values[0]})
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.63)
    for mode in sys.argv[1:]:
        if mode=='fit':learn()
        elif mode in ('learn','test'):project(mode)
        else:raise ValueError(mode)
