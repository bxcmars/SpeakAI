"""Reference-dependent CTC alignment and raw timing features. No annotated phone sequences used."""
from frames import *
from ctc import CTC
from scipy.special import log_softmax
from functools import lru_cache
import re
lex1=LOCAL/'models/pronunciation/mfa/english_us_arpa.dict'
lex2=DATA/'speechocean762-release/speechocean762/resource/lexicon.txt'
V=json.loads((CTC/'vocab.json').read_text())
BLANK=V['[PAD]']
@lru_cache(maxsize=1)
def lexicon():
    d={}
    for f,skip in [(lex1,5),(lex2,1)]:
        for line in f.read_text('utf8').splitlines():
            tokens=line.split()
            if not tokens:continue
            word=tokens[0].upper()
            start=skip if skip==1 or tokens[1][0].isdigit() else 1
            phones=[re.sub('[012]','',x) for x in tokens[start:]]
            if not phones or any(p not in V for p in phones):continue
            p=float(tokens[1]) if start==5 else -1
            if word not in d or p>d[word][0]:
                d[word]=(p,[V[s] for s in phones])
    return {word:v[1] for word,v in d.items()}
def words(text):
    return re.findall("[a-zA-Z]+(?:'[a-zA-Z]+)*",text.replace('’',"'").upper())
def ref(text):
    seq=[];wids=[];miss=[]
    for i,w in enumerate(words(text)):
        phones=lexicon().get(w)
        if not phones:
            miss.append(w);phones=[V['[UNK]']]
        seq+=phones
        wids.extend([i]*len(phones))
    return np.array(seq,dtype=np.int64),np.array(wids),miss
def dp(lp,phones):
    # CTC Viterbi. Blank separators are optional except between identical symbols.
    T=len(lp); U=2*len(phones)+1
    sym=np.full(U,BLANK,dtype=int);sym[1::2]=phones
    prev=np.full(U+2,-1e8,dtype=np.float32)
    prev[2]=0
    penalty=np.full(U,-1e8,dtype=np.float32)
    penalty[3::2]=np.where(phones[1:]==phones[:-1],-1e8,0)
    trace=np.empty((T,U),np.int8)
    buf=np.empty((3,U),np.float32)
    frame=lp[:,sym]
    for t in range(T):
        buf[0]=prev[2:]
        buf[1]=prev[1:-1]
        buf[2]=prev[:-2]+penalty
        trace[t]=buf.argmax(0)
        prev[2:]=buf.max(0)+frame[t]
    j=U-2+prev[-2:].argmax()
    if prev[j+2]<-1e7:return None
    pos=np.empty(T,np.int32)
    for t in range(T-1,-1,-1):
        pos[t]=j
        j-=trace[t,j]
    idx=np.where(pos%2)[0]
    best=np.full(len(phones),-1,dtype=np.int32)
    for t in idx:
        i=pos[t]//2
        if best[i]<0 or lp[t,phones[i]]>lp[best[i],phones[i]]:best[i]=t
    assert (best>=0).all()
    return pos,best
def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a):
        v=[i+1]
        for j,y in enumerate(b):
            v.append(min(v[-1]+1,prev[j+1]+1,prev[j]+int(x!=y)))
        prev=v
    return prev[-1]
def stats(x):
    if not len(x):return [0.]*6
    return [x.mean(),x.std(),x.min(),x.max(),*np.percentile(x,[10,50])]
def analyze(logits,text,detail=False):
    target,wids,miss=ref(text)
    if len(target)==0:raise ValueError('empty reference')
    lp=log_softmax(logits.astype('float32'),axis=-1)
    best=lp.argmax(1)
    emit=(best!=BLANK)&(best!=np.r_[-1,best[:-1]])
    decoded=best[emit]
    D=edit(target,decoded)
    n=len(target)
    a=dp(lp,target)
    valid=a is not None
    if valid:pos,idx=a
    else:
        pos=np.zeros(len(lp),int)
        idx=np.linspace(0,len(lp)-1,n,dtype=int)
    grade=lp[idx,target]
    margin=grade-lp[idx].max(1)
    speech=lp[idx,:39]
    conf=grade-speech.max(1)
    norm=lp.max(1)
    path=np.full(len(lp),BLANK)
    path[pos%2==1]=target[pos[pos%2==1]//2]
    cost=(norm-lp[np.arange(len(lp)),path])
    times=idx*.02+.0125
    gaps=np.diff(times)
    lexical=np.diff(wids)>0
    word_mean=np.bincount(wids,weights=margin)/np.bincount(wids)
    e=np.exp(lp)
    entropy=-(e*lp).sum(1)
    span=times[-1]-times[0]+.04
    total=len(lp)*.02
    voiced=emit.sum()/len(lp)
    pause=gaps[gaps>.30].sum()/span
    vals=[n,len(decoded)/n,D/n,float(valid),len(miss)/len(word_mean),voiced,n/span,span/total,pause,cost.sum()/n,
        np.mean(margin<-3),np.mean(margin<-8),np.mean(conf<-.25),np.mean(word_mean<-5),
        (idx[0]+1)/len(lp),1-(idx[-1]+1)/len(lp),len(word_mean)/span]
    for v in [np.exp(grade),margin,conf,word_mean,gaps,gaps[lexical],gaps[~lexical],cost,entropy,entropy[emit]]:
        vals+=stats(v)
    x=np.array(vals,np.float32)
    if not np.isfinite(x).all():raise ValueError('nonfinite alignment')
    if not detail:return x
    return x,dict(valid=bool(valid),unresolved=miss,edit_ratio=float(D/n),cost=float(cost.sum()/n),
        decoded_count=len(decoded),expected_count=n,peak_seconds=times.round(4).tolist(),words=words(text),
        word_ids=wids.tolist(),margin=margin.round(3).tolist(),targets=target.tolist(),gap_share=float(pause))
if __name__=='__main__':
    from corpus import load_rows
    rows=load_rows()
    print('missing',sorted(set(w for r in rows for w in ref(r['reference'])[2])))
    for r in rows[:3]:
        x,y=analyze(np.load(OUT/'ctc'/(r['id']+'.npy')),r['reference'],True)
        print(x.shape,r['reference'],y)

