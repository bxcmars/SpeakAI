"""Speaker-disjoint, word-adjacent insertion evidence adaptation. R003.9 E2 is the same-fold source."""
import data9 as q
from data9 import OUT,BASE,torch,np,time,sha,sys,json
from evidence9 import F,within_phone,group_gap
from extra30 import ExtraHead,extend,targets
from align_loss import consistency
from validation import metrics
ROOT=None
PLAN=None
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
    model=ExtraHead(**c['config']);model.import_original(c['weights'])
    return model.to('cuda'),c['config'],sha(source)
def fit(d,v,h,tr,ev,k):
    path=ROOT/f'fold{k}.pt'
    seed=PLAN['seed']+115*k
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net,cfg,sig=load_model(k)
    net.center_new(d,tr)
    parts=[[],[]]
    for name,w in net.named_parameters():parts[int(name.startswith(('special.','events.','merge.')))].append(w)
    opt=torch.optim.AdamW([{'params':p} for p in parts],lr=PLAN['lr'],weight_decay=.023,fused=True)
    events=h['event'].cuda()
    boost=gpu([4.,8.,6.,4.,4.,6.])
    n=PLAN['epochs']
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,[PLAN['lr'],.0014],epochs=n,steps_per_epoch=len(tr)//40,pct_start=.2)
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
            y=y0[i]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state=torch.cuda.get_rng_state()
                out=net(*ori)
                torch.cuda.set_rng_state(state)
                pert=net(*aug)
            z,w,logits,o,a,sev,identity,added=out
            e=z-y
            sent=((.48*e.square()+.52*e.abs())*scale).sum(1)
            word=F.binary_cross_entropy_with_logits(o,wy,reduction='none')
            werr=.68*(w-gs[wloc]).square()+.82*(word*scw).mean(2)
            wloss=(werr*valid*(1+.4*wy[:,:,1])).sum(1)/valid.sum(1).clamp_min(1)
            phone=-(logits.log_softmax(-1)*ph).sum(-1)
            ploss=(phone*(1+1.5*ph[:,:,0])).sum(1)/ph.sum((1,2)).clamp_min(1)
            hard=F.binary_cross_entropy_with_logits(a,aux[i],reduction='none').mean(1)
            pair=consistency(out[:4],pert[:4],mask,valid,.7)
            sample=1.+.9*(-y[:,0]-.55).clamp(0,2)
            loss=((sent+wloss+.9*ploss+.64*hard+1.5*pair)*sample).mean()
            same=within_phone(sev,ori[0],ph,mask,sp[i])
            ok=(ph[:,:,2]>=.79)&mask
            cls=F.cross_entropy(identity.transpose(1,2),ori[0],reduction='none')
            rec=(cls*ok).sum()/ok.sum().clamp_min(1.)
            loss=loss+.34*(same+.58*rec)
            loss=loss+PLAN['gap']*group_gap(z[:,0],y[:,0],sp[i])
            event_loss=F.binary_cross_entropy_with_logits(added,events[wloc],reduction='none',pos_weight=boost)
            evloss=(event_loss.mean(2)*valid).sum(1)/valid.sum(1).clamp_min(1)
            loss=loss+.72*(evloss*sample).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step();sched.step()
        if epoch in (0,n-1):print(ROOT.name,k,epoch+1,round(loss.item(),4),'seconds',round(time.perf_counter()-start,1),'peak MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    model=ToGPU(net)
    pred=q.evaluate(model,d,ev)
    aug=q.evaluate(model,v,ev)
    tmp=path.with_suffix('.partial.pt')
    torch.save(dict(weights=net.state_dict(),config=cfg,seed=seed,fold=k,plan=PLAN,initial=sig),tmp);tmp.replace(path)
    q.safe_write(path.with_suffix('.npz'),ix=ev,**pred,**{'alt_'+key:value for key,value in aug.items()})
def run(name):
    global ROOT,PLAN
    assert name in ('e16b','e16')
    ROOT=BASE/name
    PLAN=dict(epochs=8,lr=2.8e-4,seed=1443,gap=.70,control=name=='e16b',source=sha(OUT/'insert30.py'),module=sha(OUT/'extra30.py'),run=sha(OUT/'train30.py'))
    q.DEVICE='cpu'
    torch.cuda.set_per_process_memory_fraction(.20)
    ROOT.mkdir(exist_ok=True)
    d=q.load('train');v=q.load('voice');h=q.labels(d)
    h['event']=torch.from_numpy(targets())
    d=extend(d,PLAN['control']);v=extend(v,PLAN['control'])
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
    print(ROOT.name,m['MAE'],m['PCC'],m['worst'],m['under40']['positive_mean'],flush=True)
if __name__=='__main__':run(sys.argv[1])
