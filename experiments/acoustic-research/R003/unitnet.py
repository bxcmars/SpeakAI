"""Gated reference-phone encoder with word-accuracy auxiliary supervision."""
from train import *
def pack(rows,phone_x,zipped=None,unitdir='units'):
    lengths=[];target=[];wids=[];nums=[];ctx=[];word=[];cov=[]
    for q in rows:
        k=q['id']
        with np.load(OUT/unitdir/(k+'.npz')) as z:
            target.append(z['tar']);wids.append(z['wi']);nums.append(z['num']);ctx.append(z['h'])
        lengths.append(len(target[-1]))
        cov.append(phone_x[k])
        w=np.array([np.mean(s['accuracy'])*10 for s in q['raw']['words']])
        assert len(w)==wids[-1][-1]+1
        word.append(np.pad(w,(0,20-len(w)),constant_values=-1))
    ln=np.array(lengths)
    a=lambda val:torch.as_tensor(val,device=DEVICE)
    d=dict(ids=[z['id'] for z in rows],starts=a(np.cumsum(ln)-ln),lengths=a(ln),lens=ln,tar=a(np.concatenate(target)),
        wi=a(np.concatenate(wids)),num=a(np.concatenate(nums)),ctx=a(np.concatenate(ctx)),word=a(np.stack(word).astype('float32')),
        x=a(np.stack(cov).astype('float32')),y=np.stack([r['y'] for r in rows]).astype('float32'),sp=np.array([r['speaker'] for r in rows]))
    if zipped:
        a1=np.load(OUT/zipped)
        assert list(a1['ids'])==d['ids'] and np.array_equal(a1['n'],ln)
        d['zip']=a(a1['seq'])
    d['label']=a((d['y']-Y0)/YS)
    return d
def unit_batch(d,ix):
    T=int(d['lens'][ix].max())
    i=torch.as_tensor(ix,device=DEVICE)
    t=torch.arange(T,device=DEVICE)[None,:]
    mask=t<d['lengths'][i,None]
    pos=(t+d['starts'][i,None])*mask.long()
    return (d['tar'][pos],d['wi'][pos],d['num'][pos],d['ctx'][pos],d['x'][i],mask,d['zip'][pos] if 'zip' in d else None),d['label'][i],d['word'][i]
def word_map(wi,mask):
    return (wi[:,:,None]==torch.arange(20,device=wi.device)[None,None,:]).float()*mask[:,:,None]
class UnitNet(nn.Module):
    def __init__(self,dim=768,zip_dim=0,hidden=96,drop=.22,context='conv',layers=4):
        super().__init__()
        self.context=context
        self.register_buffer('mean',torch.zeros(85))
        self.register_buffer('scale',torch.ones(85))
        self.register_buffer('umean',torch.zeros(57))
        self.register_buffer('uscale',torch.ones(57))
        self.mix=nn.Parameter(torch.zeros(layers))
        self.phone=nn.Embedding(43,24)
        self.adapt=nn.Sequential(nn.LayerNorm(dim,elementwise_affine=False),nn.Dropout(drop),nn.Linear(dim,64),nn.GELU())
        self.extra=nn.Sequential(nn.Linear(85,32),nn.GELU(),nn.Dropout(drop))
        self.ziphead=nn.Sequential(nn.LayerNorm(zip_dim,elementwise_affine=False),nn.Dropout(drop),nn.Linear(zip_dim,48),nn.GELU()) if zip_dim else None
        self.merge=nn.Sequential(nn.Linear(24+57+64+(48 if zip_dim else 0),hidden),nn.LayerNorm(hidden),nn.GELU())
        self.conv=nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=1),nn.GELU(),nn.Dropout(drop),nn.Conv1d(hidden,hidden,3,padding=1))
        if context=='attention':
            self.att=nn.MultiheadAttention(hidden,4,dropout=drop,batch_first=True)
        self.word=nn.Sequential(nn.Linear(hidden,48),nn.GELU(),nn.Dropout(drop),nn.Linear(48,1))
        self.pool=nn.Linear(hidden,2)
        self.head=nn.Sequential(nn.Linear(4*hidden+32+2,96),nn.GELU(),nn.Dropout(drop),nn.Linear(96,5))
    def forward(self,tar,wi,num,ctx,x,mask,zip_features=None):
        h=self.adapt((ctx*self.mix.softmax(0).to(ctx.dtype)[None,None,:,None]).sum(2).float())
        val=[self.phone(tar),((num-self.umean)/self.uscale).clamp(-5,5),h]
        if self.ziphead is not None:val.append(self.ziphead(zip_features.float()))
        z=self.merge(torch.cat(val,-1))*mask[:,:,None]
        # Never feed the right padding response of the first convolution into real phones.
        local=self.conv[0](z.transpose(1,2)).masked_fill(~mask[:,None,:],0.)
        local=self.conv[3](self.conv[2](self.conv[1](local))).transpose(1,2)
        z=z+local*mask[:,:,None]
        if self.context=='attention':
            z=z+self.att(z,z,z,key_padding_mask=~mask,need_weights=False)[0]
        w=self.pool(z).float().masked_fill(~mask[:,:,None],-1e4).softmax(1)
        wm=word_map(wi,mask)
        with torch.autocast(device_type=x.device.type,enabled=False):
            mean=torch.bmm(w.transpose(1,2),z.float())
            std=(torch.bmm(w.transpose(1,2),z.float().square())-mean.square()).clamp_min(1e-5).sqrt()
            den=wm.sum(1)
            words=torch.bmm(wm.transpose(1,2),z.float())/den.clamp_min(1)[:,:,None]
        pw=self.word(words).float().squeeze(-1)
        valid=den>0
        wx=torch.stack([(pw*valid).sum(-1)/valid.sum(-1),pw.masked_fill(~valid,100.).amin(-1)],1)
        features=self.extra(((x-self.mean)/self.scale).clamp(-5,5))
        return self.head(torch.cat([mean.flatten(1),std.flatten(1),features,wx],1)).float(),pw
@torch.no_grad()
def unit_predict(net,d,ids,ret_words=False):
    net.eval()
    z=np.zeros((len(d['y']),5))
    zw=np.zeros((len(d['y']),20))
    for ix in batches(d,ids,64):
        inputs,_,_=unit_batch(d,ix)
        with torch.autocast('cuda',dtype=torch.float16):
            a,b=net(*inputs)
            z[ix]=a.cpu().numpy();zw[ix]=b.cpu().numpy()
    v=(z[ids]*YS+Y0).clip(0,100)
    return (v,(zw[ids]*20+80).clip(0,100)) if ret_words else v
def fit_units(d,fit,dev,save,seed=23,balance=.3,epochs=26,context='conv',aux=.6,select=True):
    start=time.perf_counter()
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    cfg=dict(layers=d['ctx'].shape[1],zip_dim=d['zip'].shape[-1] if 'zip' in d else 0,context=context)
    net=UnitNet(**cfg).to(DEVICE)
    x=d['x'][fit]
    num=d['num'][torch.isin(torch.repeat_interleave(torch.arange(len(d['lens']),device=DEVICE),d['lengths']),torch.tensor(fit,device=DEVICE))]
    net.mean.copy_(x.mean(0));net.scale.copy_(x.std(0).clamp_min(.0001))
    net.umean.copy_(num.mean(0));net.uscale.copy_(num.std(0).clamp_min(.0001))
    optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.025,fused=True)
    batch=48
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,.0015,epochs=epochs,steps_per_epoch=(len(fit)+batch-1)//batch,pct_start=.14)
    scaler=torch.amp.GradScaler('cuda',init_scale=2048)
    weights=torch.tensor([1,.65,.3,.2,.16],device=DEVICE)
    best=float('inf')
    for ep in range(epochs):
        net.train()
        for idx in batches(d,fit,batch,rng):
            inputs,y,w=unit_batch(d,idx)
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred,word=net(*inputs)
            err=abs(pred-y)
            loss=((.6*err**2+.4*err)*weights).sum(1)
            loss=loss+aux*(((word-(w-80)/20)**2)*(w>=0)).sum(1)/(w>=0).sum(1)
            loss=(loss*(1+balance*((-y[:,0]-.5).clamp(0,2)))).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(net.parameters(),3.)
            scaler.step(optim);scaler.update();sched.step()
        if not select and ep!=epochs-1:continue
        pred=unit_predict(net,d,dev)
        m=scores(d['y'][dev,0],pred[:,0],d['sp'][dev])
        val=m['MAE']+.18*m['top5']+.08*m['lowMAE']
        if val<best:
            best=val; best_m=m;best_ep=ep+1
            torch.save(dict(net=net.state_dict(),cfg=cfg,epoch=ep+1,seed=seed),save)
            np.save(save.with_suffix('.dev.npy'),pred)
    print(save.name,best_ep,summary(best_m),'elapsed',round(time.perf_counter()-start,2),'peak',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
def load_unit(save):
    state=torch.load(save,map_location=DEVICE,weights_only=True)
    net=UnitNet(**state['cfg']).to(DEVICE)
    net.load_state_dict(state['net'])
    return net.eval()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--zip',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[23,42])
    p.add_argument('--balance',type=float,nargs='+',default=[0.,.6])
    p.add_argument('--contexts',nargs='+',default=['conv','attention'])
    p.add_argument('--epochs',type=int,default=26)
    a=p.parse_args()
    rows=[r for r in load_rows() if r['part']!='test']
    fit,dev=[np.array([i for i,r in enumerate(rows) if r['part']==part]) for part in ('fit','dev')]
    d=pack(rows,getextra('phone_train'),'zu_train.npz' if a.zip else None)
    print('input',d['ctx'].shape,d['num'].shape,flush=True)
    for ctx in a.contexts:
        for bal in a.balance:
            for seed in a.seeds:
                save=OUT/'models'/f'unit{int(a.zip)}_{ctx}_{bal}_{seed}.pt'
                fit_units(d,fit,dev,save,seed,bal,a.epochs,ctx)

