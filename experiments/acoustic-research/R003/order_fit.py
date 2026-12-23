"""Cross-speaker multi-task training. No final-partition features are needed by fit()."""
from compare import *
from grain import Grain
import torch.nn.functional as F
import sys
from ordered import Ordered,ordered_targets
from alt_train import augmented
M=OUT/'orderfolds'
# A second family that learns each expert distribution and includes differences in speaker quality.
PLANS=[(False,'conv',0.,201,18,.72),(False,'conv',3.,241,18,.72),
       (True,'conv',0.,201,18,.72),(True,'conv',3.,241,18,.72),
       (False,'att',0.,289,18,.72),(True,'att',0.,289,18,.72)]
def cost(z,y,strength):
    # Percentage anchors 40 for the requested band and 3 for annotation softness.
    # Fixed before fitting. y is the mean of five real ratings, not adjusted.
    delta=z-y
    gate=torch.sigmoid((-1.75-y[:,0])*(20/3))
    above=.5*(delta[:,0].relu()+delta[:,1].relu())
    # A pairwise difference penalty preserves ordering across the range.
    rank=F.smooth_l1_loss(z[:,0]-z[:,0].roll(1),y[:,0]-y[:,0].roll(1),reduction='none',beta=.5)
    return strength*gate*(.65*above+.35*above.square())+.25*rank
def dataset(src,zipa):
    rows=[r for r in load_rows() if (r['part']=='test')==(src=='test')]
    d=augmented(sample_data(rows,2 if zipa else 0,src),'large')
    if src=='test':return d
    with np.load(OUT/('targets_'+src+'.npz')) as q:
        assert list(q['ids'])==d['ids'] and np.array_equal(q['tar'],d['tar'].cpu().numpy())
        d['ordinal']=ordered_targets(torch.as_tensor(q['raters'],device=DEVICE,dtype=torch.float32))
        raw=q['ph']
        target=np.stack([(raw==i).sum(1)/5 for i in (0,1,2)],axis=1)
        ww=np.zeros((len(rows),20,4),np.float32)
        w=q['wf']
        offset=0
        for i,n in enumerate(q['nw']):
            ww[i,:n]=np.stack([(w[offset:offset+n]<threshold).mean(1) for threshold in (2,6,8,10)],1)
            offset+=n
        assert offset==len(w)
        d['ph']=torch.as_tensor(target,dtype=torch.float32,device=DEVICE)
        d['ww']=torch.as_tensor(ww,device=DEVICE)
    return d
def target_batch(d,index,mask):
    i=torch.as_tensor(index,device=DEVICE)
    pos=(torch.arange(mask.shape[1],device=DEVICE)[None,:]+d['starts'][i,None])*mask.long()
    return d['ph'][pos]*mask[:,:,None],d['ww'][i]
@torch.no_grad()
def evaluate(model,d,ids):
    model.eval()
    pred=np.zeros((len(d['ids']),5))
    word=np.zeros((len(d['ids']),20))
    ordinal=np.zeros((len(d['ids']),20,4))
    phones=np.zeros((len(d['ids']),int(d['lens'].max()),3))
    for ix in batches(d,ids,64):
        inputs,_,_=unit_batch(d,ix)
        with torch.autocast('cuda',dtype=torch.float16):
            z,w,p,o=model(*inputs)
        pred[ix]=(z.cpu().numpy()*YS+Y0).clip(0,100)
        word[ix]=(w.cpu().numpy()*20+80).clip(0,100)
        ordinal[ix]=o.sigmoid().cpu().numpy()
        phones[ix,:p.shape[1]]=p.softmax(-1).cpu().numpy()
    return dict(pred=pred[ids],word=word[ids],ordinal=ordinal[ids],phones=phones[ids])
def fit(d,tr,te,save,plan,k):
    zipa,kind,bal,seed,epochs,aux=plan
    start=time.perf_counter()
    seed+=k*100
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    cfg=dict(zip_dim=d['zip'].shape[-1] if zipa else 0,context=kind,base_width=d['ctx'].shape[2],base_layers=d['ctx'].shape[1]-2)
    model=Ordered(**cfg).to(DEVICE)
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
        for ix in batches(d,tr,batch,rng):
            inputs,y,w=unit_batch(d,ix)
            truth,wt=target_batch(d,ix,inputs[5])
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                z,words,ph,ordinal,levels=model.outputs(*inputs)
            err=abs(z-y)
            sent=((.55*err.square()+.45*err)*weights).sum(1)
            m=(w>=0)
            werr=(words-(w-80)/20).square()
            wbce=F.binary_cross_entropy_with_logits(ordinal,wt,reduction='none').mean(2)
            word=((.65*werr+aux*wbce)*m).sum(1)/m.sum(1)
            phone=-(ph.log_softmax(-1)*truth).sum((1,2))/truth.sum((1,2)).clamp_min(1.)
            ordered=F.binary_cross_entropy_with_logits(levels,d['ordinal'][ix],reduction='none').mean((1,2))
            loss=(sent+word+aux*phone+cost(z,y,bal)+2.5*ordered).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),3.)
            scaler.step(opt);scaler.update();schedule.step()
    result=evaluate(model,d,te)
    assert all(np.isfinite(a).all() for a in result.values())
    torch.save(dict(net=model.state_dict(),cfg=cfg,epoch=epochs,seed=seed),save)
    np.savez(save.with_suffix('.val.npz'),**result,ix=te)
    print(save.name,summary(scores(d['y'][te,0],result['pred'][:,0],d['sp'][te])),'secs',round(time.perf_counter()-start,2),flush=True)
def load_model(p):
    state=torch.load(p,map_location='cpu',weights_only=True)
    model=Ordered(**state['cfg'])
    model.load_state_dict(state['net'])
    return model.eval().to(DEVICE)
def run(js,src):
    M.mkdir(exist_ok=True)
    current=None
    for j in js:
        zipa=PLANS[j][0]
        if zipa!=current:
            if current is not None:del d
            d=dataset(src,zipa)
            current=zipa
        if src=='train':
            f=split(d['sp'])
            output={}
            for k in range(5):
                tr=np.where(f!=k)[0];te=np.where(f==k)[0]
                assert not set(d['sp'][tr])&set(d['sp'][te])
                p=M/f'g{j}_{k}.pt'
                if not (p.exists() and p.with_suffix('.val.npz').exists()):fit(d,tr,te,p,PLANS[j],k)
                with np.load(p.with_suffix('.val.npz')) as z:
                    assert np.array_equal(z['ix'],te)
                    for key in ['pred','word','ordinal','phones']:
                        if key not in output:output[key]=np.zeros((len(f),*z[key].shape[1:]),np.float32)
                        output[key][te]=z[key]
            np.savez(M/f'oof{j}.npz',**output,ids=d['ids'],fold=f)
            print('OOF',j,summary(scores(d['y'][:,0],output['pred'][:,0],d['sp'])),flush=True)
        else:
            preds=[evaluate(load_model(M/f'g{j}_{k}.pt'),d,np.arange(len(d['ids']))) for k in range(5)]
            np.savez(M/f'test{j}.npz',**{key:np.array([p[key] for p in preds]).mean(0) for key in preds[0]},ids=d['ids'])
if __name__=='__main__':
    assert sys.argv[1] in ('train','test')
    run([int(i) for i in sys.argv[2:]] or range(len(PLANS)),sys.argv[1])
