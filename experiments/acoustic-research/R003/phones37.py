"""Whole-article phonetic coverage, independent of ASR words, confidence and reference timing.
Only exact, ordered HuBERT phone peaks qualify. This measure cannot establish pronunciation correctness.
"""
import numpy as np
from article_text34 import normalize
from article_phonetic34 import GROUP

def sequence(ref,obs,vocab):
    """Affine global alignment of separated peaks, with a smaller penalty for a near-phone substitution.
    Return ordered exact matches only. A peak cannot be credited to multiple expected phones."""
    n,m=len(ref),len(obs)
    if (n+1)*(m+1)>60000000:raise ValueError('sequence_too_long')
    classes=np.arange(max(vocab.values())+1,dtype=np.int32)+100
    for k,idx in vocab.items():
        if k in GROUP:classes[idx]=GROUP[k]
    obs=np.asarray(obs,int)
    # Integer costs in tenths. Positive gaps can span any number of target words.
    extend=4;opening=31
    left=np.arange(m+1,dtype=np.int32)*extend
    best=left+opening;best[0]=0
    deleted=np.full(m+1,10**8,np.int32)
    trace=np.zeros((n+1,m+1),np.uint8)
    trace[0,1:]=2;trace[0,2:]|=8
    sym=classes[obs]
    substitution={k:np.where(obs==k,-20,np.where(sym==classes[k],3,11)).astype(np.int32) for k in set(ref)}
    for i,k in enumerate(ref,1):
        cont=deleted+extend;new=best+extend+opening
        deleted=np.minimum(cont,new)
        diag=np.empty_like(best);diag[0]=10**8
        diag[1:]=best[:-1]+substitution[k]
        candidate=np.minimum(diag,deleted)
        gap=np.empty_like(best);gap[0]=10**8
        gap[1:]=np.minimum.accumulate(candidate[:-1]-left[:-1])+left[1:]+opening
        best=np.minimum(candidate,gap)
        ptr=(deleted<diag).astype(np.uint8)
        ptr[gap<candidate]=2
        ptr|=((cont<new).astype(np.uint8)<<2)
        ptr[1:]|=((gap[:-1]<candidate[:-1]+opening).astype(np.uint8)<<3)
        trace[i]=ptr
    i,j=n,m
    path=[];op=int(trace[i,j])&3
    while i or j:
        flag=int(trace[i,j])
        if op==0:
            if i==0 or j==0:raise ValueError('broken_trace')
            i-=1;j-=1
            if ref[i]==obs[j]:path.append((i,j))
        elif op==1:
            if not i:raise ValueError('broken_deletion')
            i-=1
            if flag&4:continue
        else:
            if not j:raise ValueError('broken_insertion')
            j-=1
            if flag&8:continue
        op=int(trace[i,j])&3
    return path[::-1]
def evidence(doc,logits,lexicon,vocab,seconds):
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
    if not len(peak) or not ref or (len(ref)+1)*(len(peak)+1)>60000000:
        out['status']='no_usable_phone_events' if not len(peak) else ('unknown_lexicon' if not ref else 'sequence_too_long')
        return out
    path=sequence(ref,classes,vocab)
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
