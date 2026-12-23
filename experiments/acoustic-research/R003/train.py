from corpus import *
from network import *
import argparse,random
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=True
DEVICE='cuda'
Y0=np.array([75,75,75,75,95],np.float32)
YS=np.array([20,20,20,20,15],np.float32)
def get_cov(r,extras):
    if extras is not None:return extras[r['id']]
    return energy(read(DATA/r['wav']),r['reference'])
def samples(rows,backbone,extra=None):
    seq=[];x=[];y=[];sp=[]
    for r in rows:
        seq.append(reduce_frames(np.load(OUT/backbone/(r['id']+'.npy'))))
        x.append(get_cov(r,extra))
        y.append(r['y'])
        sp.append(r['speaker'])
    n=np.array([len(q) for q in seq])
    start=np.cumsum(n)-n
    xx=np.array(x,np.float32)
    assert np.isfinite(xx).all()
    return dict(frames=torch.tensor(np.concatenate(seq),device=DEVICE),starts=torch.tensor(start,device=DEVICE),
        lengths=torch.tensor(n,device=DEVICE),lens=n,x=xx,y=np.array(y,np.float32),sp=np.array(sp))
def get_batch(d,index):
    T=int(d['lens'][index].max())
    ix=torch.as_tensor(index,device=DEVICE)
    t=torch.arange(T,device=DEVICE)[None,:]
    mask=t<d['lengths'][ix,None]
    pos=(t+d['starts'][ix,None])*mask.long()
    return d['frames'][pos],mask,d['cov'][ix],d['label'][ix]
def batches(d,ids,size,rng=None):
    ordered=ids[np.argsort(d['lens'][ids]*(1 if rng is None else rng.uniform(.75,1.25,len(ids))))]
    bb=[ordered[i:i+size] for i in range(0,len(ids),size)]
    if rng:rng.shuffle(bb)
    return bb
@torch.no_grad()
def predict(net,d,ids):
    net.eval()
    z=np.zeros((len(d['x']),5))
    for ix in batches(d,ids,64):
        seq,mask,cov,_=get_batch(d,ix)
        with torch.autocast('cuda',dtype=torch.float16):
            z[ix]=net(seq,mask,cov).cpu().numpy()
    return (z[ids]*YS+Y0).clip(0,100)
def train(d,fit,dev,save,seed,mode='conv',balance=0.,epochs=26,hidden=72,drop=.25):
    started=time.perf_counter()
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    random.seed(seed)
    cfg=dict(dim=d['frames'].shape[-1],cov=d['x'].shape[1],hidden=hidden,mode=mode,drop=drop)
    net=TemporalHead(**cfg).to(DEVICE)
    optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,.0015,epochs=epochs,steps_per_epoch=(len(fit)+31)//32,pct_start=.15)
    scaler=torch.amp.GradScaler('cuda')
    lower=d['x'][fit].mean(0)
    scale=d['x'][fit].std(0).clip(.0001)
    d['cov']=torch.as_tensor(((d['x']-lower)/scale).clip(-6,6),device=DEVICE)
    d['label']=torch.as_tensor((d['y']-Y0)/YS,device=DEVICE)
    weights=torch.tensor([1.,.55,.32,.28,.12],device=DEVICE)
    best=float('inf');by=None
    for epoch in range(epochs):
        net.train()
        for idx in batches(d,fit,32,rng):
            x,mask,c,y=get_batch(d,idx)
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=net(x,mask,c)
            loss=((pred-y)**2*weights).sum(1)
            w=1.+balance*((-y[:,0]-.5).clamp(0,2))
            loss=(loss*w).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            scaler.step(optim);scaler.update()
            sched.step()
        pred=predict(net,d,dev)
        m=scores(d['y'][dev,0],pred[:,0],d['sp'][dev])
        val=m['MAE']+.18*m['top5']+.08*m['lowMAE']
        if np.isfinite(val) and val<best:
            best=val;by=m
            torch.save(dict(net=net.state_dict(),cfg=cfg,mean=torch.tensor(lower),scale=torch.tensor(scale),epoch=epoch+1,seed=seed),save)
            np.save(save.with_suffix('.dev.npy'),pred)
        if epoch%6==5:print(epoch+1,round(val,4),round(best,4),flush=True)
    print(save.name,summary(by),'elapsed',round(time.perf_counter()-started,1),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
def load_net(save,d):
    state=torch.load(save,map_location=DEVICE,weights_only=True)
    net=TemporalHead(**state['cfg']).to(DEVICE)
    net.load_state_dict(state['net'])
    d['cov']=((torch.as_tensor(d['x'],device=DEVICE)-state['mean'])/state['scale']).clamp(-6,6)
    d['label']=torch.as_tensor((d['y']-Y0)/YS,device=DEVICE)
    return net.eval()
def getextra(name):
    if name=='energy':return None
    a=np.load(OUT/(name+'.npz'))
    return dict(zip(a['ids'],a['x']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('backbone',choices=['base','frames'])
    p.add_argument('covariates')
    p.add_argument('--seeds',type=int,nargs='+',default=[17])
    p.add_argument('--modes',nargs='+',default=['conv','mean'])
    p.add_argument('--balance',type=float,nargs='+',default=[0.])
    p.add_argument('--epochs',type=int,default=26)
    a=p.parse_args()
    rows=[r for r in load_rows() if r['part']!='test']
    fit,dev=[np.array([i for i,r in enumerate(rows) if r['part']==part]) for part in ('fit','dev')]
    d=samples(rows,a.backbone,getextra(a.covariates))
    print('cache',d['frames'].shape,'fit',len(fit),'dev',len(dev),flush=True)
    folder=OUT/'models'
    folder.mkdir(exist_ok=True)
    for mode in a.modes:
        for bal in a.balance:
            for seed in a.seeds:
                save=folder/f'{a.backbone}_{a.covariates}_{mode}_{bal}_{seed}.pt'
                train(d,fit,dev,save,seed,mode,bal,a.epochs)
