"""Conservative adjacent phone recurrence. A hint for listening, separate from decoding and grading."""
from functools import lru_cache
import numpy as np
CLASSES=('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW','SH ZH','F V','S Z','K G','T D','B P','CH JH','DH TH')
GROUP={u:i for i,g in enumerate(CLASSES) for u in g.split()}
def coarse(seq):
    return [GROUP.get(p,p) for p in seq]
def near(a,b):
    if len(a)>len(b):a,b=b,a
    last=list(range(len(a)+1))
    for j,y in enumerate(b):
        new=[j+1]
        for i,x in enumerate(a):new.append(min(new[-1]+1,last[i+1]+1,last[i]+int(x!=y)))
        last=new
    return 1.-last[-1]/max(1,len(b))
def repeats(x,t,ref):
    n=len(ref)
    if not 3<=n<=12 or len(x)<max(6,2*n-2) or len(x)>2*n+5:return None
    key=coarse(ref);symbols=coarse(x)
    best=None
    for a in range(min(3,len(x))):
        for m in range(a+max(n-1,3),min(a+n+2,len(x)-2)):
            if symbols[a]!=symbols[m] or symbols[a]!=key[0] or not .18<=t[m]-t[a]<=1.95:continue
            left=x[a:m];shape=symbols[a:m]
            if len(set(left))<3 or 0 not in shape:continue
            p=near(key,shape)
            if p<.73:continue
            for r in range(m+max(n-1,3,len(left)-1),min(len(x),m+min(len(left)+1,n+1))+1):
                if len(x)-r>2:continue
                duration1=t[m-1]-t[a];duration2=t[r-1]-t[m]
                if min(duration1,duration2)<.105 or max(duration1,duration2)>2.5*min(duration1,duration2):continue
                right=x[m:r]
                same=near(left,right)
                if same<.73 or same*min(len(left),len(right))<2.9:continue
                other=near(key,symbols[m:r])
                if other<.73:continue
                value=same+.40*(p+other)-.035*(a+len(x)-r)
                if best is None or value>best[0]:
                    best=(value,dict(repeat_onsets=[round(float(t[a]),4),round(float(t[m]),4)],
                        end_peak_s=round(float(t[r-1]),4),phone_sequences=[left,right],ordered_similarity=round(same,3)))
    return best[1] if best else None
def check_repeats(logits,t,heard,content,doc,lexicon,vocab,blank):
    symbols=logits.argmax(-1)
    peaks=np.flatnonzero((symbols!=blank)&(symbols!=np.r_[-1,symbols[:-1]]))
    times=peaks*.02+.0125
    inv={i:k for k,i in vocab.items()}
    phones=[inv.get(symbols[i],'?') for i in peaks]
    out=[]
    for k,link in enumerate(content['links']):
        j=link['observed']
        if link['mode']!='matched' or j is None or k in content['insertions'] or k+1 in content['insertions']:continue
        w=heard[j]['text']
        if j and heard[j-1]['text']==w or j+1<len(heard) and heard[j+1]['text']==w:continue
        ref=[inv[i] for i in lexicon.get(w.upper(),[])]
        if len(ref)<3:continue
        start=heard[j-1].get('last_peak_s',heard[j-1]['end'])+.008 if j else max(0.,heard[j]['start']-1.3)
        end=heard[j+1].get('first_peak_s',heard[j+1]['start'])-.008 if j+1<len(heard) else min(t.seconds,heard[j]['end']+1.3)
        if end-start<.31 or end-start>3.25:continue
        a,b=np.searchsorted(times,[start,end])
        cue=repeats(phones[a:b],times[a:b],ref)
        if not cue:continue
        out.append(dict(id='acoustic-repeat-%04d'%(len(out)+1),kind='possible_repetition',
            reference_indices=[k],observed_indices=[j],before_index=k,reference=[doc['words'][k]['text']],heard=[w],
            replay_seconds=[round(max(0.,cue['repeat_onsets'][0]-.24),4),round(min(t.seconds,cue['end_peak_s']+.28),4)],
            source='phone_sequence_only',review='needs_review',phone_recurrence=cue,
            sentence=doc['words'][k]['sentence'],paragraph=doc['words'][k]['paragraph']))
    return out
def prefix(x,y):
    count=0
    for a,b in zip(x,y):
        if a!=b:break
        count+=1
    if min(len(x),len(y))-count<2:return 0
    if count<3 or len(set(x[:count]))<2 or 0 not in coarse(x[:count]):return 0
    return count
def acoustic_restarts(logits,t,heard,content,doc,vocab,blank):
    symbols=logits.argmax(-1)
    peaks=np.flatnonzero((symbols!=blank)&(symbols!=np.r_[-1,symbols[:-1]]))
    times=peaks*.02+.0125
    inv={i:k for k,i in vocab.items()}
    phones=[inv.get(symbols[i],'?') for i in peaks]
    anchors=np.array([s.get('first_peak_s',s['start']) for s in heard])
    ix={j['observed']:j['reference'] for j in content['links'] if j['observed'] is not None}
    anchors_ok={j['observed'] for j in content['links'] if j['mode']=='matched'}
    for e in content['events']:
        for j in e['observed_indices']:ix.setdefault(j,e['before_index'])
    out=[]
    spans=[(0.,0.)]+t.quiet(0,t.seconds,.18)+[(t.seconds,t.seconds)]
    def ph(a,b):
        l,r=np.searchsorted(times,[a-.035,b+.045])
        return phones[l:r],times[l:r]
    for k in range(1,len(spans)-1):
        left,start=spans[k]
        if start-left<.21:continue
        after,pts=ph(start,min(start+3.,spans[k+1][0]))
        if len(after)<5:continue
        cand=np.flatnonzero((anchors>=start-.14)&(anchors<start+.45))
        if not len(cand):continue
        base=ix.get(int(cand[0]))
        if base is None or base>=len(doc['words']):continue
        if sum(j in anchors_ok for j in range(int(cand[0]),int(cand[0])+5))<2:continue
        for _,a in reversed(spans[max(0,k-3):k]):
            if start-a>4.3:break
            if left-a<.28:continue
            before,prev=ph(a,left)
            if len(before)>25 or len(before)<5:continue
            count=prefix(before,after)
            if not count or min(prev[count-1]-prev[0],pts[count-1]-pts[0])<.085:continue
            # Never reinterpret a normally aligned preceding phrase as an aborted attempt.
            spoken=np.flatnonzero((anchors>=a-.06)&(anchors<left+.05)).tolist()
            if any(j in anchors_ok for j in spoken):continue
            if any(e['kind'] in ('possible_repetition','possible_self_correction') and
                   e['replay_seconds'][0]<left and e['replay_seconds'][1]>a for e in content['events']+out):continue
            item=doc['words'][base]
            out.append(dict(id='restart-%04d'%(len(out)+1),kind='possible_self_correction',
                reference_indices=[],observed_indices=spoken,before_index=base,reference=[],
                heard=[heard[j]['text'] for j in spoken],source='repeated_phone_prefix',review='needs_review',
                sentence=item['sentence'],paragraph=item['paragraph'],
                replay_seconds=[round(max(0.,a-.20),4),round(min(t.seconds,pts[min(count+2,len(pts)-1)]+.25),4)],
                restart_evidence=dict(first_onset_s=round(float(prev[0]),4),second_onset_s=round(float(pts[0]),4),
                    shared_prefix=before[:count],first_continuation=before[count:count+3],
                    next_continuation=after[count:count+3],between_seconds=[left,start])))
            break
    return out
