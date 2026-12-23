"""Join prompt phone peaks to frozen encoder contexts. No ground-truth data in this transform."""
from align import *
from scipy.special import softmax
def window(values,t,d=2):
    ix=np.clip(t[:,None]+np.arange(-d,d+1),0,len(values)-1)
    return values[ix].mean(1,dtype=np.float32)
def segments(h,logits,text):
    target,wids,unknown=ref(text)
    post=log_softmax(logits,axis=-1)
    result=dp(post,target)
    if result is None: ix=np.linspace(0,len(logits)-1,len(target),dtype=int)
    else:_,ix=result
    pe=post[ix]
    m=pe[np.arange(len(target)),target]
    mx=pe.max(1)
    tim=np.r_[ix[0],np.diff(ix)]
    nxt=np.r_[np.diff(ix),len(post)-ix[-1]]
    counts=np.bincount(wids)
    feats=np.stack([np.log1p(tim),np.log1p(nxt),np.log1p(counts[wids]),np.log1p(len(ix)/len(post))*np.ones_like(m),
        np.r_[1,np.diff(wids)],np.r_[np.diff(wids),1],np.exp(m),np.exp(mx),np.sqrt(np.maximum(-m,0)),
        mx-m,pe[:,:39].max(1)-m,pe[:,BLANK],(pe.argmax(1)==target),post[:,BLANK].mean()*np.ones_like(m)],1)
    logdist=np.exp(pe*.45)
    hs=window(h,ix)
    return ix,target,wids,np.c_[feats,logdist].astype('float32'),hs
def zipseg(z,ix):
    t=ix-1
    lp=z['p0']
    q=softmax(lp*.55,axis=-1)
    return np.c_[window(q,t,3),window(z['p3'],t,3),window(z['p5'],t,3),window(z['p7'],t,3)]
def saveunits(part,use_zip=False):
    from corpus import load_rows
    rows=[r for r in load_rows() if (r['part']=='test')==(part=='test')]
    ids=[];acc=[];start=time.perf_counter()
    for n,r in enumerate(rows,1):
        k=r['id']
        if use_zip:
            v=np.load(OUT/'units'/(k+'.npz'))
            with np.load(OUT/'zip'/(k+'.npz')) as z:
                acc.append(zipseg(z,v['ix']).astype('float16'))
        else:
            ix,tar,wi,num,h=segments(np.load(OUT/'base'/(k+'.npy')),np.load(OUT/'ctc'/(k+'.npy')),r['reference'])
            assert wi[-1]+1==len(r['raw']['words'])
            np.savez(OUT/'units'/(k+'.npz'),ix=ix,tar=tar,wi=wi,num=num,h=h.astype('float16'))
        ids.append(k)
        if n%500==0:print(n,round(time.perf_counter()-start,2),flush=True)
    if use_zip:
        np.savez(OUT/f'zu_{part}.npz',ids=ids,seq=np.concatenate(acc),n=[len(x) for x in acc])
if __name__=='__main__':
    import sys
    (OUT/'units').mkdir(exist_ok=True)
    saveunits(sys.argv[1],'zip' in sys.argv)
