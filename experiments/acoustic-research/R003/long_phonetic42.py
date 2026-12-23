"""Exact R003.40 phone objective with checkpointed affine-gap backtracking for long input.
Keep one row pair every sqrt(8n) reference phones. Retrace a block at a time in reverse.
The original R003.37/40 functions and checksums remain intact.
"""
import math,numpy as np
from article_phonetic34 import GROUP
from article_text34 import normalize
from phones37 import sequence

def trace_budget(n,m,block=None):
    if min(n,m)<0:raise ValueError('negative_length')
    size=max(1,int(math.sqrt(8*n))) if block is None else int(block)
    if size<1:raise ValueError('block_size')
    return dict(rows_per_block=size,full_path_bytes=(n+1)*(m+1),
        path_buffer_bytes=(min(size,n)+8*((n+size-1)//size))*(m+1))

def checkpoint_path(ref,observed,vocab,block=None):
    n=len(ref);m=len(observed);width=m+1
    if not n or not m:return []
    if n>200000 or m>60000:raise ValueError('outside_article_input_bounds')
    size=trace_budget(n,m,block)['rows_per_block']
    obs=np.asarray(observed,dtype=np.int32)
    ref=np.asarray(ref,dtype=np.int32)
    if obs.ndim!=1 or ref.ndim!=1 or max(int(max(obs)),int(max(ref)))>=256 or min(int(min(obs)),int(min(ref)))<0:
        raise ValueError('unexpected_phone_id')
    classes=np.arange(256,dtype=np.int32)+100
    for symbol,k in vocab.items():
        if symbol in GROUP:classes[k]=GROUP[symbol]
    families=classes[obs]
    cost={k:np.where(obs==k,-20,np.where(families==classes[k],3,11)).astype(np.int32) for k in set(ref)}
    left=np.arange(width,dtype=np.int32)*4
    huge=100000000;diag=np.empty(width,np.int32);diag[0]=huge
    gap=np.empty(width,np.int32);gap[0]=huge
    def advance(prev,deleted,k,ptr=None):
        # Costs and strict tie-breaking match sequence(). Never infer an arbitrary cut between blocks.
        stay=deleted+4;begin=prev+35;delete=np.minimum(stay,begin)
        diag[1:]=prev[:-1]+cost[k]
        candidate=np.minimum(diag,delete)
        gap[1:]=np.minimum.accumulate(candidate[:-1]-left[:-1])+left[1:]+31
        if ptr is not None:
            ptr[:]=delete<diag
            ptr[gap<candidate]=2
            ptr|=(stay<begin).astype(np.uint8)<<2
            ptr[1:]|=(gap[:-1]<candidate[:-1]+31).astype(np.uint8)<<3
        return np.minimum(candidate,gap),delete
    best=left+31;best[0]=0;deleted=np.full(width,huge,np.int32)
    saved=[]
    for k in range(0,n,size):
        saved.append((best,deleted))
        if k+size<n:
            for token in ref[k:k+size]:best,deleted=advance(best,deleted,token)
    trace=np.empty((min(size,n),width),np.uint8)
    i=n;j=m;follow=None;pairs=[]
    while i>0:
        start=((i-1)//size)*size
        best,deleted=saved.pop()
        for offset,token in enumerate(ref[start:i]):
            best,deleted=advance(best,deleted,token,trace[offset])
        while i>start:
            code=int(trace[i-1-start,j])
            op=(code&3) if follow is None else follow
            follow=None
            if op==0:
                if j<=0:raise ValueError('bad_diagonal')
                i-=1;j-=1
                if ref[i]==obs[j]:pairs.append((i,j))
            elif op==1:
                i-=1
                if code&4:follow=1
            elif op==2:
                if j<=0:raise ValueError('bad_horizontal')
                j-=1
                if code&8:follow=2
            else:raise ValueError('invalid_pointer')
    return pairs[::-1]

# Keep extraction, counting, timing and evidence semantics equivalent to phones37.
def measure(doc,logits,lexicon,vocab,seconds,force=False):
    if (logits.ndim!=2 or logits.shape[1]<=max(vocab.values()) or not np.isfinite(logits).all()
        or not np.isfinite(seconds) or seconds<=0):raise ValueError('bad_phone_input')
    greedy=np.argmax(logits,axis=1)
    peak=np.flatnonzero((greedy!=vocab['[PAD]'])&(greedy!=np.r_[-1,greedy[:-1]])&(greedy!=vocab.get('[UNK]',-1)))
    peak=peak[peak*.02+.0125<seconds]
    classes=greedy[peak]
    times=peak*.02+.0125
    ref=[];owner=[];words=[]
    for w in doc['words']:
        i=w['index'];t=w['text']
        p=lexicon.get(t.upper(),lexicon.get(normalize(t).upper(),[]))
        ref.extend(p);owner.extend([i]*len(p))
        words.append(dict(index=i,expected=len(p),support=0 if p else None,range_seconds=None))
    out=dict(status='measured',method='ordered_exact_ctc_peaks',expected=len(ref),observed=len(peak),
        matched=0,words=words,sentences=[],unsupported_sentences=[],longest_unsupported_words=0,unknown_words=sum(not w['expected'] for w in words))
    if not len(peak) or not ref:
        out['status']='no_usable_phone_events' if not len(peak) else 'unknown_lexicon'
        return out
    fn=checkpoint_path if force or (len(ref)+1)*(len(peak)+1)>60_000_000 else sequence
    path=fn(ref,classes,vocab)
    out['matched']=len(path)
    for a,b in path:
        w=words[owner[a]]
        w['support']+=1
        stamp=round(float(times[b]),4)
        if w['range_seconds'] is None:w['range_seconds']=[max(0.,round(stamp-.01,4)),min(seconds,round(stamp+.011,4))]
        else:w['range_seconds'][1]=min(seconds,round(stamp+.011,4))
    if len(path)<min(6,len(ref)) or len(path)<.18*min(len(ref),len(peak)):
        out['status']='no_reliable_alignment'
        return out
    streak=0
    for w in words:
        streak=(streak+1) if w['support']==0 else 0
        out['longest_unsupported_words']=max(streak,out['longest_unsupported_words'])
    for s in doc['sentences']:
        unit=words[s['first']:s['stop']]
        hits=sum(w['support'] or 0 for w in unit)
        expected=sum(w['expected'] for w in unit)
        unknown=sum(w['expected']==0 for w in unit)
        sparse=expected>=6 and hits<=2 and hits*7<expected and unknown*5<=len(unit)
        summary=dict(index=s['index'],expected=expected,support=hits,unknown=unknown,sparse=sparse)
        out['sentences'].append(summary)
        if sparse:out['unsupported_sentences'].append(s['index'])
    return out
