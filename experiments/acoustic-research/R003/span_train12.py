"""Fit only on pre-existing training audio. Source and constructed labels have separate tasks."""
from frames import *
from span11 import *
import sys
B=OUT/'model9'
torch.set_num_threads(2)
device='cpu'
def t(x):return torch.as_tensor(x,device=device)
def xdata(part):
    d=np.load(B/(part+'.npz'))
    u=np.load(B/f'optional_{part}.npz')
    assert np.array_equal(d['ids'],u['ids']) and np.array_equal(d['nw'],u['n'])
    x=np.c_[d['margins'][:,:42],u['x']].astype('float32')
    assert not x[:,4].any() and x.shape[1]==143
    return x,d['nw'],d['ids']
def training():
    orig,n,ids=xdata('train')
    aug=np.load(OUT/'occupancy_train.npz')
    assert sha(OUT/'occupancy_train.npz')=='f31d76edb7683ec39a50e11aba8f327f81044a46908acdb8b8d7544b47497027'
    z=np.load(OUT/'targets_train.npz')
    assert np.array_equal(z['ids'],ids) and np.array_equal(np.repeat(ids,2),aug['ids'])
    a=np.c_[aug['x'],np.load(B/'optional_train.npz')['aug']].astype('float32')
    a[:,4]=0
    grades=z['wf']
    aux=np.stack([(grades<k).mean(1) for k in (2,4,6,8,10)],-1)
    raw=np.c_[np.zeros(len(orig)),aux]
    artificial=np.c_[aug['missing'],np.zeros((len(a),5))]
    y=t(np.concatenate([raw,artificial]).astype('float32'))
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    n=t(np.r_[n,aug['n']].astype('int64'))
    x,m,idx=bundle(t(np.concatenate([orig,a])),n)
    completion=t((z["raters"][:,4].mean(1)/100).astype("float32"))
    return x,m,y[idx],t(np.r_[fold,np.repeat(fold,2)]),n,completion
def train():
    t0=time.perf_counter()
    x,m,y,fold,n,completion=training()
    out=torch.zeros_like(y)
    assert x.shape[-1]==143
    for k in range(5):
        torch.manual_seed(93810+k)
        model=Span().to(device)
        tr=torch.where(fold!=k)[0];te=torch.where(fold==k)[0]
        raw=tr[tr<2500]
        aug=tr[tr>=2500]-2500
        assert torch.equal(raw.repeat_interleave(2),aug//2)
        with torch.no_grad():
            rows=x[tr][m[tr]]
            model.center.copy_(rows.mean(0))
            model.scale.copy_(rows.std(0).clamp_min(1.e-4))
        opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.04)
        epochs=14
        schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0025,epochs=epochs,steps_per_epoch=40,pct_start=.10)
        for epoch in range(epochs):
            model.train()
            for ix in raw[torch.randperm(len(raw))].split(50):
                j=torch.cat([ix,2500+ix*2,2501+ix*2])
                logits=model(x[j],m[j])
                loss=F.binary_cross_entropy_with_logits(logits,y[j],reduction='none')
                # Unknown unsupported originals do not receive a forced no-gap target.
                good=m[j]*torch.where(j[:,None]<2500,(1-y[j][:,:,1])**2,1.)
                confidence=((completion[ix]-.85)/.15).clamp(0,1)
                good[:len(ix)]*=1.+2.*confidence[:,None]
                gap=(loss[:,:,0]*good).sum()/good.sum()
                support=(logits[:len(ix),:,0].sigmoid()-.60).clamp_min(0.)/.40
                covered=1.-(support*m[ix]).sum(1)/n[ix]
                complete_error=F.smooth_l1_loss(covered,completion[ix],beta=.05)
                votes=(loss[:50,:,1:].mean(2)*m[ix]).sum()/m[ix].sum()
                loss0=gap+.60*votes+.78*complete_error
                opt.zero_grad(set_to_none=True)
                loss0.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.5,error_if_nonfinite=True)
                opt.step();schedule.step()
        model.eval()
        with torch.inference_mode():
            out[te]=model(x[te],m[te]).sigmoid()
        torch.save(model.state_dict(),B/f'span12_{k}.pt')
        print('span',k,round(loss0.item(),4),round(time.perf_counter()-t0,1),flush=True)
    assert torch.isfinite(out).all()
    np.savez(B/'span12_oof.npz',real=out[:2500][m[:2500]].cpu().numpy(),aug=out[2500:][m[2500:]].cpu().numpy(),fold=fold.cpu().numpy())
def project(part):
    x,n,ids=xdata(part)
    values=[]
    for k in range(5):
        model=Span()
        model.load_state_dict(torch.load(B/f'span12_{k}.pt',map_location='cpu',weights_only=True))
        model.eval()
        values.append(run_model(model,t(x),t(n.astype('int64'))).cpu().numpy())
    np.savez(B/f'span12_{part}.npz',p=np.mean(values,0),ids=ids)
    print(part,len(ids),len(x))
if __name__=='__main__':
    for part in sys.argv[1:]:
        if part=='train':train()
        else:project(part)
