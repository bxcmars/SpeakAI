"""Fine-tune the final three WavLM Base+ blocks from cached exact layer 9 sequences."""
from train import *
from base_frames import BaseFrames
import warnings
warnings.filterwarnings('ignore',message='Support for mismatched key_padding_mask')
class Tail(nn.Module):
    def __init__(self,backbone,cov=85):
        super().__init__()
        enc=backbone.net.encoder
        self.layers=nn.ModuleList(list(enc.layers)[9:])
        with torch.no_grad():
            bias=enc.layers[0].attention.compute_bias(1120,1120).detach().half()
        self.register_buffer('bias',bias,persistent=False)
        self.head=TemporalHead(768,cov,72,'mean',.23)
    def forward(self,x,mask,cov):
        b,t=x.shape[:2]
        pb=self.bias[:,:t,:t].repeat(b,1,1)
        state=x.float()
        z=[state]
        for i,layer in enumerate(self.layers):
            state=layer(state,attention_mask=mask,position_bias=pb,index=i+9)[0]
            z.append(state)
        return self.head(torch.stack(z,dim=2).half(),mask,cov)
def tail_samples(rows,extra):
    seq=[np.load(OUT/'base'/(r['id']+'.npy'))[:,2].copy() for r in rows]
    n=np.array([len(q) for q in seq])
    assert n.max()<=1120
    return dict(frames=torch.tensor(np.concatenate(seq),device=DEVICE),starts=torch.tensor(np.cumsum(n)-n,device=DEVICE),
        lengths=torch.tensor(n,device=DEVICE),lens=n,x=np.array([extra[r['id']] for r in rows],np.float32),
        y=np.array([r['y'] for r in rows],np.float32),sp=np.array([r['speaker'] for r in rows]))
@torch.no_grad()
def evaluate_tail(net,d,ids):
    net.eval()
    z=np.zeros((len(d['x']),5))
    for ix in batches(d,ids,8):
        seq,mask,cov,_=get_batch(d,ix)
        with torch.autocast('cuda',dtype=torch.float16):
            z[ix]=net(seq,mask,cov).cpu().numpy()
    return (z[ids]*YS+Y0).clip(0,100)
def fit_tail(d,fit,dev,save,seed=23,epochs=10,rate=1e-5,balance=.35):
    started=time.perf_counter()
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    base=BaseFrames('cpu')
    net=Tail(base).to(DEVICE)
    del base
    optim=torch.optim.AdamW([{'params':net.layers.parameters(),'lr':rate},{'params':net.head.parameters(),'lr':.001}],weight_decay=.015,fused=True)
    batch=8
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,[rate,.001],epochs=epochs,steps_per_epoch=(len(fit)+batch-1)//batch,pct_start=.13)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.)
    lower=d['x'][fit].mean(0)
    scale=d['x'][fit].std(0).clip(.0001)
    d['cov']=torch.as_tensor(((d['x']-lower)/scale).clip(-6,6),device=DEVICE)
    d['label']=torch.as_tensor((d['y']-Y0)/YS,device=DEVICE)
    weights=torch.tensor([1.,.60,.30,.25,.13],device=DEVICE)
    best=float('inf')
    print('trainable',sum(p.numel() for p in net.parameters()),'max frames',d['lens'].max(),flush=True)
    for epoch in range(epochs):
        net.train()
        for j,idx in enumerate(batches(d,fit,batch,rng)):
            x,mask,c,y=get_batch(d,idx)
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=net(x,mask,c)
            diff=(pred-y).abs()
            loss=((diff**2*.65+diff*.35)*weights).sum(1)
            w=1.+balance*((-y[:,0]-.5).clamp(0,2))
            loss=(loss*w).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            scaler.step(optim);scaler.update();sched.step()
        pred=evaluate_tail(net,d,dev)
        m=scores(d['y'][dev,0],pred[:,0],d['sp'][dev])
        val=m['MAE']+.18*m['top5']+.08*m['lowMAE']
        if np.isfinite(val) and val<best:
            best=val
            torch.save(dict(net=net.state_dict(),mean=torch.tensor(lower),scale=torch.tensor(scale),epoch=epoch+1,seed=seed),save)
            np.save(save.with_suffix('.dev.npy'),pred)
        print(epoch+1,round(val,4),round(best,4),summary(m),'elapsed',round(time.perf_counter()-started,1),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=23)
    p.add_argument('--rate',type=float,default=1e-5)
    p.add_argument('--balance',type=float,default=.35)
    p.add_argument('--epochs',type=int,default=10)
    a=p.parse_args()
    rows=[r for r in load_rows() if r['part']!='test']
    fit,dev=[np.array([i for i,r in enumerate(rows) if r['part']==part]) for part in ('fit','dev')]
    d=tail_samples(rows,getextra('phone_train'))
    fit_tail(d,fit,dev,OUT/'models'/f'tail_{a.seed}.pt',seed=a.seed,epochs=a.epochs,rate=a.rate,balance=a.balance)
