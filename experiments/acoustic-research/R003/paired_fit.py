"""Train same-speaker matched nuisance invariance without assigning any grades to derivatives."""
from alt_train import *
from align_loss import consistency
import gc
# With/without ZIPA, training weight, coupling to the real view, low-score focus, seed, epochs, type.
OPTIONS=[(False,.55,0.,0.,71,14,'conv'),(True,.55,0.,0.,71,14,'conv'),
 (False,1.6,.5,.35,211,17,'conv'),(True,1.6,.5,.35,211,17,'conv'),
 (False,3.,.8,.18,805,20,'att'),(True,3.,.8,.18,805,20,'att')]
FIELDS=['pred','word','ordinal','phones']
def view(d,name,backbone):
    rows=[]
    root=OUT/f'paired_{name}'
    for i,k in enumerate(d['ids']):
        with np.load(root/(k+'.npz')) as z:
            row=[z[t] for t in ('cov','num','h','zip','tar','wi')]
        assert len(row[1])==d['lens'][i]
        if backbone!='large':
            row[2][:,:5,:]=np.load(root/(k+'_'+backbone+'.npy'))
        rows.append(row)
    result={**d}
    for pos,key in enumerate(('x','num','ctx','zip','tar','wi')):
        arr=(np.stack if key=='x' else np.concatenate)([z[pos] for z in rows])
        tensor=torch.as_tensor(arr,dtype=d[key].dtype,device=DEVICE)
        assert d[key].shape==tensor.shape and torch.isfinite(tensor).all()
        if pos>3:assert torch.equal(tensor,d[key])
        else:result[key]=tensor
    return result
def fit_pair(d,v,tr,te,save,plan,k):
    zipa,weight,couple,bal,seed,epochs,kind=plan
    start=time.perf_counter()
    seed+=k*100
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    cfg=dict(zip_dim=d['zip'].shape[-1] if zipa else 0,context=kind,base_width=d['ctx'].shape[2],base_layers=d['ctx'].shape[1]-2)
    model=Grain(**cfg).to(DEVICE)
    x=d['x'][tr]
    num=d['num'][torch.isin(torch.repeat_interleave(torch.arange(len(d['lens']),device=DEVICE),d['lengths']),torch.tensor(tr,device=DEVICE))]
    model.mean.copy_(x.mean(0));model.scale.copy_(x.std(0).clamp_min(.0001))
    model.umean.copy_(num.mean(0));model.uscale.copy_(num.std(0).clamp_min(.0001))
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.03,fused=True)
    batch=48
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0014,epochs=epochs,steps_per_epoch=(len(tr)+batch-1)//batch,pct_start=.14)
    scaler=torch.amp.GradScaler('cuda',init_scale=2048)
    weights=torch.tensor([1,.8,.30,.23,.12],device=DEVICE)
    for ep in range(epochs):
        model.train()
        beta=weight*min(1.,(ep+1)/4)
        for ix in batches(d,tr,batch,rng):
            inputs,y,w=unit_batch(d,ix)
            transformed=unit_batch(v,ix)[0]
            truth,wt=target_batch(d,ix,inputs[5])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                # Align dropout on the two views so it cannot inflate the penalty.
                state=torch.cuda.get_rng_state()
                outputs=model(*inputs)
                torch.cuda.set_rng_state(state)
                other=model(*transformed)
            z,words,ph,ordinal=outputs
            err=abs(z-y)
            sent=((.55*err.square()+.45*err)*weights).sum(1)
            m=(w>=0)
            werr=(words-(w-80)/20).square()
            wbce=F.binary_cross_entropy_with_logits(ordinal,wt,reduction='none').mean(2)
            word=((.65*werr+.7*wbce)*m).sum(1)/m.sum(1)
            phone=-(ph.log_softmax(-1)*truth).sum((1,2))/truth.sum((1,2)).clamp_min(1.)
            paired=consistency(outputs,other,inputs[5],m,couple)
            total=sent+word+.7*phone+paired*beta
            loss=(total*(1+bal*(-y[:,0]-.5).clamp(0,2))).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            scaler.step(opt);scaler.update();schedule.step()
    result=evaluate(model,d,te)
    separate=evaluate(model,v,te)
    assert all(np.isfinite(a).all() for a in [*result.values(),*separate.values()])
    torch.save(dict(net=model.state_dict(),cfg=cfg,epoch=epochs,seed=seed,train=plan),save)
    extras={'alt_'+k:v for k,v in separate.items()}
    np.savez(save.with_suffix('.val.npz'),**result,**extras,ix=te)
    diff=np.abs(result['pred'][:,0]-separate['pred'][:,0])
    print(save.name,summary(scores(d['y'][te,0],result['pred'][:,0],d['sp'][te])),'change95',round(np.quantile(diff,.95),3),
          'secs',round(time.perf_counter()-start,2),'peakMB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
def launch_paired(name,backbone,src,ids):
    base=OUT/f'invariant_{name}_{backbone}'
    base.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    d=augmented(dataset(src,True),backbone)
    if src=='train':
        v=view(d,name,backbone)
        f=split(d['sp'])
        gc.collect();torch.cuda.empty_cache()
        print('views',len(f),len(set(d['sp'])),int(torch.cuda.memory_allocated()/2**20),flush=True)
    for j in ids:
        if src=='train':
            output={}
            for k in range(5):
                tr=np.where(f!=k)[0];te=np.where(f==k)[0]
                assert not set(d['sp'][tr])&set(d['sp'][te])
                p=base/f'g{j}_{k}.pt'
                if not (p.exists() and p.with_suffix('.val.npz').exists()):
                    fit_pair(d,v,tr,te,p,OPTIONS[j],k)
                with np.load(p.with_suffix('.val.npz')) as z:
                    assert np.array_equal(z['ix'],te)
                    for field in FIELDS+['alt_'+t for t in FIELDS]:
                        if field not in output:output[field]=np.zeros((len(f),*z[field].shape[1:]),np.float32)
                        output[field][te]=z[field]
            np.savez(base/f'oof{j}.npz',**output,ids=d['ids'],fold=f)
            diff=np.abs(output['pred'][:,0]-output['alt_pred'][:,0])
            print('OOF',name,backbone,j,summary(scores(d['y'][:,0],output['pred'][:,0],d['sp'])),'change',np.percentile(diff,[50,95]),flush=True)
        elif src=='test':
            preds=[evaluate(load_model(base/f'g{j}_{k}.pt'),d,np.arange(len(d['ids']))) for k in range(5)]
            np.savez(base/f'test{j}.npz',**{field:np.array([p[field] for p in preds]).mean(0) for field in preds[0]},ids=d['ids'])
        else:raise ValueError(src)
if __name__=='__main__':launch_paired(*sys.argv[1:4],[int(z) for z in sys.argv[4:]] or range(len(OPTIONS)))
