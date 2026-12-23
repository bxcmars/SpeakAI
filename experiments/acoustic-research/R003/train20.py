"""Speaker-disjoint, label-based one-utterance decomposition. R003.9 E2 is the same-fold source."""
import data9 as q
from data9 import OUT,BASE,torch,np,time,sha,sys,json
from evidence9 import F,within_phone,group_gap
from decompose20 import SpeakerFree,baseline_targets,paired_contrast
from align_loss import consistency
from validation import metrics
ROOT=BASE/'e10'
PLAN=dict(epochs=7,lr=1.8e-4,lr_change=.00135,seed=1443,change=.65,stable=.6,rank=.5,gap=.70)
class ToGPU(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,*args):
        return self.model(*[u.to('cuda') for u in args])
def gpu(x):return torch.as_tensor(x,device='cuda')
def load_model(fold):
    f=BASE/'e2'/f'fold{fold}.pt'
    cfg=json.loads((OUT/'cal9.json').read_text('utf8'))
    source=OUT/'runtime9/assets/heads'/f'e2_{fold}.pt'
    assert sha(source)==cfg['assets'][source.name]
    c=torch.load(source,map_location='cpu',weights_only=True)
    old=torch.load(f,map_location='cpu',weights_only=True)
    assert old['fold']==c['fold']==fold
    assert all(torch.equal(old['weights'][k],v) for k,v in c['weights'].items())
    model=SpeakerFree(**c['config']);model.absorb(c['weights'])
    return model.to('cuda'),c['config'],sha(source)
def fit(d,v,h,tr,ev,k):
    path=ROOT/f'fold{k}.pt'
    seed=PLAN['seed']+115*k
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net,cfg,sig=load_model(k)
    old=[p for name,p in net.named_parameters() if not name.startswith('sent_net.change.')]
    new=list(net.sent_net.change.parameters())
    assert len(old)+len(new)==len(list(net.parameters()))
    opt=torch.optim.AdamW([{'params':old},{'params':new}],weight_decay=.023,fused=True)
    n=PLAN['epochs']
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,[PLAN['lr'],PLAN['lr_change']],epochs=n,steps_per_epoch=len(tr)//40,pct_start=.2)
    target=baseline_targets(h['y'][:,:4].numpy(),h['sp'],tr)
    assert np.isnan(target[ev]).all() and np.isfinite(target[tr]).all()
    baseline=gpu(target)
    y0,words,aux,sp,votes,gs=[h[r].cuda() for r in ['y','word','aux','speaker','votes','score']]
    scale=gpu([1.,.85,.3,.25,.12]);scw=gpu([.7,1.6,1.1,.75,.7])
    start=time.perf_counter()
    for epoch in range(n):
        net.train()
        for ix in q.grouped(tr,h['sp'],rng):
            ori,ids=q.batch(d,ix);aug,_=q.batch(v,ix)
            ori=tuple(u.cuda() for u in ori);aug=tuple(u.cuda() for u in aug)
            i,loc,wloc,valid=(u.cuda() for u in ids)
            mask=ori[5];ph=votes[loc]*mask[:,:,None];wy=words[wloc]
            y=y0[i];stable_true=baseline[i];delta_true=y[:,:4]-stable_true
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state=torch.cuda.get_rng_state()
                out=net(*ori)
                torch.cuda.set_rng_state(state)
                pert=net(*aug)
            z,w,logits,o,a,sev,identity,level,delta=out
            e=z-y
            sent=((.48*e.square()+.52*e.abs())*scale).sum(1)
            loss1=F.smooth_l1_loss(level,stable_true,reduction='none',beta=.2)
            loss2=F.smooth_l1_loss(delta,delta_true,reduction='none',beta=.2)
            partial=((PLAN['stable']*loss1+PLAN['change']*loss2)*scale[:4]).sum(1)
            word=F.binary_cross_entropy_with_logits(o,wy,reduction='none')
            werr=.68*(w-gs[wloc]).square()+.82*(word*scw).mean(2)
            wloss=(werr*valid*(1+.4*wy[:,:,1])).sum(1)/valid.sum(1).clamp_min(1)
            phone=-(logits.log_softmax(-1)*ph).sum(-1)
            ploss=(phone*(1+1.5*ph[:,:,0])).sum(1)/ph.sum((1,2)).clamp_min(1)
            hard=F.binary_cross_entropy_with_logits(a,aux[i],reduction='none').mean(1)
            pair=consistency(out[:4],pert[:4],mask,valid,.7)
            sample=1.+.9*(-y[:,0]-.55).clamp(0,2)
            loss=((sent+partial+wloss+.9*ploss+.64*hard+1.5*pair)*sample).mean()
            same=within_phone(sev,ori[0],ph,mask,sp[i])
            ok=(ph[:,:,2]>=.79)&mask
            cls=F.cross_entropy(identity.transpose(1,2),ori[0],reduction='none')
            rec=(cls*ok).sum()/ok.sum().clamp_min(1.)
            loss=loss+.34*(same+.58*rec)
            loss=loss+PLAN['gap']*group_gap(z[:,0],y[:,0],sp[i])
            loss=loss+PLAN['rank']*paired_contrast(z[:,0],y[:,0],sp[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step();sched.step()
        if epoch in (0,n-1):print('E10',k,epoch+1,round(loss.item(),4),'seconds',round(time.perf_counter()-start,1),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    model=ToGPU(net)
    pred=q.evaluate(model,d,ev)
    aug=q.evaluate(model,v,ev)
    tmp=path.with_suffix('.partial.pt')
    torch.save(dict(weights=net.state_dict(),config=cfg,seed=seed,fold=k,plan=PLAN,initial=sig),tmp);tmp.replace(path)
    q.safe_write(path.with_suffix('.npz'),ix=ev,**pred,**{'alt_'+key:value for key,value in aug.items()})
def run():
    q.DEVICE='cpu'
    torch.cuda.set_per_process_memory_fraction(.20)
    ROOT.mkdir(exist_ok=True)
    d=q.load('train');v=q.load('voice');h=q.labels(d)
    assert np.array_equal(d['ids'],v['ids']) and torch.equal(d['tar'],v['tar'])
    f=h['fold'];pred={}
    for k in range(5):
        path=ROOT/f'fold{k}.pt'
        tr=np.flatnonzero(f!=k);ev=np.flatnonzero(f==k)
        assert len(tr)==2000 and len(ev)==500 and not set(h['sp'][tr])&set(h['sp'][ev])
        if not (path.exists() and path.with_suffix('.npz').is_file()):fit(d,v,h,tr,ev,k)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['plan']==PLAN and saved['fold']==k
        with np.load(path.with_suffix('.npz')) as u:
            assert np.array_equal(u['ix'],ev)
            for key in u.files:
                if key=='ix':continue
                if key not in pred:pred[key]=np.full((len(f),*u[key].shape[1:]),np.nan,dtype='float32')
                pred[key][ev]=u[key]
    assert all(np.isfinite(x).all() for x in pred.values())
    q.safe_write(ROOT/'oof.npz',**pred,ids=d['ids'],fold=f)
    y=h['y'][:,0].numpy()*20+75;x=pred['pred'][:,0]
    m=metrics(y,x,h['sp'],float(y.mean()))
    print('E10',m['MAE'],m['PCC'],m['worst'],m['under40']['positive_mean'],flush=True)
if __name__=='__main__':run()
