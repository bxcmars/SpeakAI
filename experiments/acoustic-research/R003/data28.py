"""Batch hidden frames independently from the expert targets."""
from data9 import *
from lora28 import BASE_SHA
from extend22 import extend
def attach(d):
    d=extend(d,True)
    src=BASE/('hidden28_'+d['src']+'.npz')
    with np.load(src) as z:
        assert z['base']==BASE_SHA and np.array_equal(z['ids'],d['ids']) and np.array_equal(z['n'],d['n'])
        lens=z['lens']
        offsets=lens.cumsum()-lens
        seq=torch.from_numpy(z['seq'])
        ix=torch.from_numpy(z['ix'].astype('int64'))
    assert len(seq)==lens.sum() and len(ix)==d['n'].sum()
    assert (ix.numpy()>=0).all() and (ix.numpy()<np.repeat(lens,d['n'])).all()
    d.update(hseq=seq.to('cuda'),hl=lens,hs=offsets,hi=ix)
    return d
def chunk_order(sizes):
    order=np.argsort(-sizes,kind='stable')
    chunks=[];lo=0
    while lo<len(sizes):
        maximum=sizes[order[lo]]
        hi=lo+1
        while hi<len(order) and (hi-lo+1)*maximum<=3200 and sizes[order[hi]]*1.48>=maximum:
            hi+=1
        chunks.append(order[lo:hi])
        lo=hi
    return chunks,np.argsort(order)
def expanded(d,index):
    core,ids=batch(d,index)
    i,loc,wloc,valid=ids
    ix=d['hi'][loc]
    sizes=d['hl'][index]
    order,restore=chunk_order(sizes)
    chunks=[]
    for g in order:
        start=torch.as_tensor(d['hs'][index[g]],device='cuda')
        length=torch.as_tensor(sizes[g],device='cuda')
        frame=torch.arange(int(sizes[g].max()),device='cuda')
        ptr=start[:,None]+torch.minimum(frame[None,:],length[:,None]-1)
        chunks.append((d['hseq'][ptr],length,ix[g].cuda()))
    return (*core,chunks,torch.as_tensor(restore,device='cuda')),ids
def evaluate28(m,d,index):
    m.eval()
    a=sorted(index,key=lambda i:d['n'][i])
    n=len(d['ids'])
    z=dict(pred=np.zeros((n,5),'float32'),word=np.zeros((n,20),'float32'),ordinal=np.zeros((n,20,5),'float32'),
           phones=np.zeros((n,int(d['n'].max()),3),'float32'),aux=np.zeros((n,3),'float32'))
    with torch.inference_mode():
        for i in range(0,len(a),56):
            ii=np.array(a[i:i+56]);inputs,info=expanded(d,ii)
            with torch.autocast('cuda',dtype=torch.float16):
                sent,w,ph,o,extra,*_=m(*inputs)
            z['pred'][ii]=(sent.cpu().numpy()*YS+Y0).clip(0,100)
            z['word'][ii]=(w.cpu().numpy()*20+80).clip(0,100)
            z['phones'][ii,:ph.shape[1]]=ph.softmax(-1).cpu().numpy()
            z['ordinal'][ii]=o.sigmoid().cpu().numpy()
            z['aux'][ii]=extra.sigmoid().cpu().numpy()
    assert all(np.isfinite(v).all() for v in z.values())
    return {k:v[index] for k,v in z.items()}

