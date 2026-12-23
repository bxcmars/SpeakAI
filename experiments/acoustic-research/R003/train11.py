"""Cross-fitted phoneme, severity and sentence supervision with no artificial score labels."""
from data9 import *
from context11 import ContextHead,leave_self_out
from focus10 import adverse,lexical_gap,word_keys,tied_targets
from evidence9 import F,within_phone,group_gap
from align_loss import consistency
from validation import metrics
import gc
# A controlled contrast ablation, a stronger minority adaptation, a two-view model.
PLANS=[
    dict(seed=430,epochs=15,contrast=0.,center=0.,balance=.35,stability=1.,gap=.0,branch=True,attention=False),
    dict(seed=430,epochs=15,contrast=.22,center=.32,balance=.35,stability=1.,gap=.4,branch=True,attention=False),
    dict(seed=848,epochs=18,contrast=.34,center=.45,balance=.90,stability=1.5,gap=.7,branch=True,attention=True),
    dict(seed=293,epochs=17,contrast=.18,center=.35,balance=.54,stability=2.,gap=.65,branch=True,attention=False,edge=True)]
PLANS=([None]*4)+[
    dict(PLANS[2],adverse=2.8,severe=1.2,lexical=0.,tie=0.),
    dict(PLANS[2],seed=712,adverse=2.8,severe=1.2,lexical=.46,tie=1.15,edge=True,gap=0.)]
PLANS += [dict(PLANS[5],seed=1020,epochs=19,attention=False,balance=.56,adverse=1.7,severe=.75,lexical=.32,tie=.65,prior=.72,delta=.86)]
def fit(d,views,h,train,test,j,fold):
    p=PLANS[j]
    root=BASE/f'e{j}'
    dest=root/f'fold{fold}.pt'
    cfg={k:p[k] for k in ['center','branch','attention']}
    seed=p['seed']+fold*115
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    net=ContextHead(**cfg).to(DEVICE)
    center=leave_self_out(h['y'][:,:4],h['speaker'],t(train))
    assert center[t(test)].isnan().all() and center[t(train)].isfinite().all()
    initialize(net,d,train)
    opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.025,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0014,epochs=p['epochs'],steps_per_epoch=len(train)//40,pct_start=.14)
    coef=t([1.,1.,.30,.24,.15]);wordscale=t([.7,1.6,1.1,.75,.7])
    # No prior calibration, age, ASR or label columns in the model's inputs.
    tic=time.perf_counter()
    for epoch in range(p['epochs']):
        net.train()
        strength=p['stability']*min(1.,(epoch+1)/4)
        for it,index in enumerate(grouped(train,h['sp'],rng)):
            inputs,(i,loc,wloc,valid)=batch(d,index)
            aux_view=views[(epoch+it)%len(views)]
            paired=batch(aux_view,index)[0]
            mask=inputs[5]
            wy=h['word'][wloc]
            ph=h['votes'][loc]*mask[:,:,None]
            y=h['y'][i];hword=h['score'][wloc]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state=torch.cuda.get_rng_state()
                out=net(*inputs)
                torch.cuda.set_rng_state(state)
                other=net(*paired)
            z,w,logits,o,aux,sev,identity,level,change=out
            e=z-y
            sent=((.48*e.square()+.52*e.abs())*coef).sum(1)
            # A single utterance must support both predictions. There are no identity features.
            prev=center[i]
            true_delta=y[:,:4]-prev
            general_err=level-prev
            delta_err=change-true_delta
            general=(general_err.square()*coef[:4]).sum(1)
            specific=((.6*delta_err.square()+.4*delta_err.abs())*coef[:4]).sum(1)
            sent=sent+p['prior']*general+p['delta']*specific
            word=F.binary_cross_entropy_with_logits(o,wy,reduction='none')
            werr=.68*(w-hword).square()+.82*(word*wordscale).mean(2)
            wloss=(werr*valid*(1+.4*wy[:,:,1]+p['severe']*(wy[:,:,1]>=.59))).sum(1)/valid.sum(1).clamp_min(1)
            phone=-(logits.log_softmax(-1)*ph).sum(-1)
            ploss=(phone*(1+1.5*ph[:,:,0])).sum(1)/ph.sum((1,2)).clamp_min(1)
            hard=F.binary_cross_entropy_with_logits(aux,h['aux'][i],reduction='none').mean(1)
            pair=consistency(out[:4],other[:4],mask,valid,.7)
            sample=1.+p['balance']*(-y[:,0]-.55).clamp(0,2)
            loss=((sent+wloss+.9*ploss+.64*hard+strength*pair)*sample).mean()
            if p['adverse']:
                # Low optimism on both overall and pronunciation accuracy, independent of the speech guard.
                penalty=.55*adverse(75+20*z[:,0],75+20*y[:,0])+.45*adverse(75+20*z[:,1],75+20*y[:,1])
                loss=loss+p['adverse']*(penalty*sample).mean()
            if p['lexical']:
                loss=loss+p['lexical']*lexical_gap(w,hword,h['token'][wloc],valid,h['speaker'][i])
            if p['tie']:
                loss=loss+p['tie']*tied_targets(z[:,0],y[:,0],h['speaker'][i])
            if p['contrast']:
                same=within_phone(sev,inputs[0],ph,mask,h['speaker'][i])
                ok=(ph[:,:,2]>=.79)&mask
                cls=F.cross_entropy(identity.transpose(1,2),inputs[0],reduction='none')
                recog=(cls*ok).sum()/ok.sum().clamp_min(1.)
                loss=loss+p['contrast']*(same+.58*recog)
            if p['gap']:
                loss=loss+p['gap']*group_gap(z[:,0],y[:,0],h['speaker'][i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step();schedule.step()
        if epoch==0 or epoch+1==p['epochs']:
            print('plan',j,fold,epoch+1,'loss',round(loss.item(),4),'seconds',round(time.perf_counter()-tic,1),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    pred=evaluate(net,d,test);pred_alt=evaluate(net,views[0],test)
    temp=dest.with_suffix('.partial.pt')
    torch.save(dict(weights=net.state_dict(),kind='context11',config=cfg,seed=seed,fold=fold,plan=p),temp);temp.replace(dest)
    valid={**pred,**{'alt_'+k:v for k,v in pred_alt.items()}}
    if len(views)>1:valid.update({'edge_'+k:v for k,v in evaluate(net,views[1],test).items()})
    safe_write(dest.with_suffix('.npz'),**valid,ix=test)
def run(names):
    d=load('train');h=labels(d);v=load('voice')
    assert np.array_equal(d['ids'],v['ids'])
    for q in ['tar','wi']:assert torch.equal(d[q],v[q])
    h['token']=word_keys(d)
    f=h['fold']
    print('training',len(d['ids']),'cached MiB',round(torch.cuda.memory_allocated()/2**20),flush=True)
    for j in names:
        root=BASE/f'e{j}';root.mkdir(exist_ok=True)
        views=[v]
        if PLANS[j].get('edge'):
            edge=load('rim')
            assert np.array_equal(edge['ids'],d['ids'])
            views.append(edge)
        result={}
        for k in range(5):
            te=np.flatnonzero(f==k);tr=np.flatnonzero(f!=k)
            assert len(tr)==2000 and not set(h['sp'][tr])&set(h['sp'][te])
            dest=root/f'fold{k}.pt'
            if not (dest.exists() and dest.with_suffix('.npz').exists()):
                fit(d,views,h,tr,te,j,k)
            with np.load(dest.with_suffix('.npz')) as z:
                assert np.array_equal(z['ix'],te)
                for key in z.files:
                    if key=='ix':continue
                    if key not in result:result[key]=np.zeros((len(f),*z[key].shape[1:]),'float32')
                    result[key][te]=z[key]
        safe_write(root/'oof.npz',**result,ids=d['ids'],fold=f)
        y=h['y'][:,0].cpu().numpy()*20+75;pred=result['pred'][:,0]
        u=metrics(y,pred,h['sp'],float(y.mean()))
        print('OOF',j,*(round(u[k],4) for k in ['MAE','PCC','worst']),round(u['under40']['positive_mean'],3),'q95',np.percentile(abs(pred-result['alt_pred'][:,0]),95),flush=True)
if __name__=='__main__':run([int(k) for k in sys.argv[1:]])
