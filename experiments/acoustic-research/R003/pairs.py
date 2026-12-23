"""Negative reference pairs are a separate audio-text consistency task, never numerical human labels."""
from align import *
from corpus import load_rows
import sys
def swap_ids(rows,seed):
    rng=np.random.default_rng(seed)
    buckets={}
    for i,r in enumerate(rows):buckets.setdefault(len(words(r['reference'])),[]).append(i)
    ids=[]
    for i,r in enumerate(rows):
        text=set(words(r['reference']))
        candidates=buckets[len(words(r['reference']))]
        sample=rng.choice(candidates,size=35)
        ok=[k for k in sample if rows[k]['speaker']!=r['speaker'] and len(text&set(words(rows[k]['reference'])))<=len(text)*.2]
        if not ok:ok=[k for k in candidates if rows[k]['speaker']!=r['speaker'] and rows[k]['reference']!=r['reference']]
        if not ok:ok=[j for j,q in enumerate(rows) if q['speaker']!=r['speaker']]
        ids.append(int(rng.choice(ok)))
    return ids
def word_data(q,text):
    target,wi,unknown=ref(text)
    t=log_softmax(q,axis=1)
    res=dp(t,target)
    if res is None:
        idx=np.linspace(0,len(t)-1,len(target),dtype=int)
        pos=np.zeros(len(t),int)
    else:pos,idx=res
    n=len(target);nw=int(wi[-1]+1)
    assigned=t[idx,target]
    margin=assigned-t[idx].max(1)
    ranks=(t[idx]>assigned[:,None]).sum(1)
    over=t[:,target]
    path=np.full(len(t),BLANK);path[pos%2==1]=target[pos[pos%2==1]//2]
    delta=t.max(1)-t[np.arange(len(t)),path]
    tmax=t.argmax(1)
    emit=(tmax!=BLANK)&(tmax!=np.r_[-1,tmax[:-1]])
    fl=(idx[:-1]+idx[1:]+1)//2
    lo=np.r_[0,fl];hi=np.r_[fl,len(t)]
    mc=np.add.reduceat(delta,lo)
    best=over.max(0); match=(margin>=-.01)
    dist=np.diff(np.r_[idx[0],idx,idx[-1]])
    alt=np.maximum.reduceat(t[:,target].max(1),lo)
    # Profile one word at a time, plus global acoustic context.
    context=np.array([n,nw,emit.sum()/n,margin.mean(),match.mean(),np.mean(margin<-5),delta.sum()/n,delta.max(),
                best.mean(),np.mean(best<-5),np.mean(ranks),np.mean(dist<=2),np.mean(dist>16),len(t)/n])
    result=[]
    for j in range(nw):
        ix=np.where(wi==j)[0];a,b=ix[0],ix[-1]
        yes=tmax[lo[a]:hi[b]][emit[lo[a]:hi[b]]]
        values=[len(ix),a/n,b/n,emit[lo[a]:hi[b]].sum()/len(ix),edit(target[ix],yes)/len(ix),
            (idx[b]-idx[a]+1)/len(ix),dist[a],dist[b+1],match[ix].mean(),np.mean(margin[ix]<-5)]
        for feat in [margin,assigned,mc,best,ranks,alt]:
            ar=feat[ix]
            values.extend((ar.mean(),ar.min(),ar.max()))
        result.append(np.r_[values,context])
    return np.array(result,dtype='float32')
def make(part):
    rows=[z for z in load_rows() if z['part']==part]
    fn=OUT/f'pairs_{part}.npz'
    alt=swap_ids(rows,20261216)
    ids=[];matched=[];other=[];actual=[];ww=[];ww2=[];truth=[];ngr=[];start=time.perf_counter()
    for i,r in enumerate(rows):
        k=r['id']
        with np.load(OUT/'neutral'/(k+'.npz')) as v:
            lp=v['logits']; x=v['cov'][8:]
        alt_ref=rows[alt[i]]['reference']
        ids.append(k)
        matched.append(x)
        other.append(analyze(lp,alt_ref))
        ww.append(word_data(lp,r['reference']))
        ww2.append(word_data(lp,alt_ref))
        raw=np.array([w['accuracy'] for w in r['raw']['words']])
        rates=(raw<2).mean(1)
        assert len(ww[-1])==len(rates)
        truth.append(rates)
        actual.append(r['y'][4])
        ngr.append(len(raw))
        if i%500==499:print(part,i+1,round(time.perf_counter()-start,1),flush=True)
    np.savez(fn,ids=ids,alt=alt,ok=matched,neg=other,coverage=actual,w=np.vstack(ww),nw=np.vstack(ww2),
              rates=np.concatenate(truth),lengths=ngr,negative_lengths=[len(x) for x in ww2])
if __name__=='__main__':
    for part in sys.argv[1:]:make(part)
