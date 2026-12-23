"""Feature-only loader, supervised labels kept separately. No learning on test or external clips."""
from frames import *
from evidence9 import PairHead,torch
from pack9 import BASE
import sys,contextlib
DEVICE='cuda'
Y0=np.array([75,75,75,75,95],np.float32)
YS=np.array([20,20,20,20,15],np.float32)
torch.set_num_threads(2)
def t(x):return torch.as_tensor(x,device=DEVICE)
def load(src):
    with np.load(BASE/f'{src}.npz',allow_pickle=False) as z:
        n=z['n'];nw=z['nw'];ids=z['ids']
        val={q:t(z[q]) for q in ['tar','wi','num','cov','ctx','zip','margins']}
    assert not val['margins'][:,4].any()
    val['cov'][:,10]=0.
    starts=n.cumsum()-n;ws=nw.cumsum()-nw
    val.update(src=src,n=n,nw=nw,ids=ids,starts=t(starts),ws=t(ws),ln=t(n),wn=t(nw))
    return val
def labels(d):
    assert d['src']=='train'
    z=np.load(OUT/'targets_train.npz')
    r=np.load(OUT/'restored_train.npz')
    old=np.load(OUT/'cleanfolds/oof0.npz')
    assert all(np.array_equal(u['ids'],d['ids']) for u in [z,r,old])
    assert np.array_equal(z['tar'],d['tar'].cpu().numpy()) and np.array_equal(r['wi'],d['wi'].cpu().numpy())
    actual=z['raters'];y=actual.mean(2).astype('float32')
    ph=r['ph']
    vote=np.stack([(ph==k).mean(1) for k in [0,1,2]],-1).astype('float32')
    w=z['wf']
    word=np.stack([(w<k).mean(1) for k in (2,4,6,8,10)],-1).astype('float32')
    k=np.add.reduceat((w<4).sum(1)>=3,d['nw'].cumsum()-d['nw'])
    aux=np.c_[k>=2,y[:,1]<50,y[:,0]<40].astype('float32')
    sp=np.load(OUT/'oof3.npz')['sp']
    assert np.allclose(np.load(OUT/'oof3.npz')['y'],y[:,0],atol=2e-5)
    fold=old['fold']
    assert len(set(zip(sp,fold)))==len(set(sp))==125
    return dict(votes=t(vote),word=t(word),score=t((w.mean(1).astype('float32')-8)/2),aux=t(aux),sp=sp,fold=fold,
        y=t((y-Y0)/YS),speaker=t(np.unique(sp,return_inverse=True)[1].reshape(-1).astype('int64')))
def batch(d,index):
    l=int(d['n'][index].max())
    ix=t(index)
    p=torch.arange(l,device=DEVICE)[None,:]
    mask=p<d['ln'][ix,None]
    pos=(p+d['starts'][ix,None])*mask.long()
    j=torch.arange(20,device=DEVICE)[None,:]
    valid=j<d['wn'][ix,None]
    ptr=(j+d['ws'][ix,None])*valid.long()
    a=[d[k][pos] for k in ('tar','wi','num','ctx')]
    return (*a,d['cov'][ix],mask,d['zip'][pos],d['margins'][ptr]),(ix,pos,ptr,valid)
def grouped(index,sp,rng):
    groups=np.stack([rng.permutation(index[sp[index]==key]) for key in np.unique(sp[index])])
    # 4 clips from one speaker in each block. Do not use speaker for prediction.
    blocks=groups.reshape(-1,4)
    rng.shuffle(blocks)
    return np.split(blocks.ravel(),len(blocks)//10)
def initialize(m,d,train):
    key=np.zeros(len(d['ids']),bool);key[train]=True
    with torch.no_grad():
        for label,x in [('phone',d['num'][t(np.repeat(key,d['n']))]),('word',d['margins'][t(np.repeat(key,d['nw']))]),('sent',d['cov'][t(key)])]:
            getattr(m,label+'_mean').copy_(x.mean(0))
            getattr(m,label+'_sig').copy_(x.std(0).clamp_min(1.e-4))
def evaluate(m,d,index):
    m.eval()
    a=sorted(index,key=lambda i:d['n'][i])
    n=len(d['ids'])
    z=dict(pred=np.zeros((n,5),'float32'),word=np.zeros((n,20),'float32'),ordinal=np.zeros((n,20,5),'float32'),
           phones=np.zeros((n,int(d['n'].max()),3),'float32'),aux=np.zeros((n,3),'float32'))
    with torch.inference_mode():
        for i in range(0,len(a),56):
            ii=np.array(a[i:i+56]);inputs,info=batch(d,ii)
            with torch.autocast('cuda',dtype=torch.float16):
                sent,w,ph,o,extra,*_=m(*inputs)
            z['pred'][ii]=(sent.cpu().numpy()*YS+Y0).clip(0,100)
            z['word'][ii]=(w.cpu().numpy()*20+80).clip(0,100)
            z['phones'][ii,:ph.shape[1]]=ph.softmax(-1).cpu().numpy()
            z['ordinal'][ii]=o.sigmoid().cpu().numpy()
            z['aux'][ii]=extra.sigmoid().cpu().numpy()
    assert all(np.isfinite(v).all() for v in z.values())
    return {k:v[index] for k,v in z.items()}
def safe_write(dest,**arrays):
    temp=dest.with_suffix('.partial.npz')
    np.savez(temp,**arrays)
    temp.replace(dest)
def model_for(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    m=PairHead(**state['config'])
    m.load_state_dict(state['weights'])
    return m.to(DEVICE).eval()

