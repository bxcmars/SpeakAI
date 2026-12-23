"""Review cues derived from the fixed article CTC clock. No changes to the sentence reader, no grading."""
from pathlib import Path
import sys,numpy as np
from scipy.special import logsumexp,log_softmax
from collections import defaultdict
from passage_records import word_window,require_research
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'runtime9'))
from stack import V,BLANK,dp,lexicon
TOKENS={v:k for k,v in V.items()}
NPHONES=V['[UNK]']
VOWELS=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
def single(q,k):
    """Likelihood of one run of each phone amid blanks relative to all blanks."""
    x=np.asarray(q,dtype=np.float64)
    if not len(x) or k>=NPHONES or k<0 or not np.isfinite(x).all():raise ValueError('phone_input')
    odds=x[:,:NPHONES]-x[:,BLANK,None]
    run=np.full(NPHONES,-np.inf)
    acc=run.copy()
    for v in odds:
        run=np.logaddexp(run,0.)+v
        acc=np.logaddexp(acc,run)
    hit=acc[k];acc[k]=-np.inf
    strongest=acc.argmax();alt=float(acc[strongest])
    return dict(competitor_advantage=float(max(0.,alt)-hit),
            alternative=int(strongest) if alt>0 else BLANK,blank_advantage=float(-hit),
            alternate_advantage=float(alt-hit),loss=float(np.logaddexp(np.logaddexp(0.,logsumexp(acc))-hit,0.)))
def extract(row,q):
    require_research(row)
    lex=lexicon()
    allowed={};phones=[];prompt=row['document']['words']
    for seg in row['segments']:
        if seg['research_score'] is None:continue
        a,b=seg['source_range_seconds']
        l=max(0,int(np.ceil((a-.0125)/.02)));h=min(len(q),int(np.ceil((b-.0125)/.02)))
        if l>=h:continue
        slots=range(seg['first'],seg['stop'])
        seq=[lex.get(prompt[i]['text'].upper(),[]) for i in slots]
        if not all(seq):continue
        target=np.array([ph for s in seq for ph in s])
        owners=[i for s,i in zip(seq,slots) for ph in s]
        lp=log_softmax(q[l:h].astype('float32'),axis=-1)
        fitted=dp(lp,target)
        if fitted is None:continue
        for w in seg['word_evidence']:
            i=w['index'];allowed[i]=(w,word_window(row,i))
        _,peaks=fitted
        edges=np.r_[0,(peaks[1:]+peaks[:-1]+1)//2,len(lp)]
        for j,(k,t,i) in enumerate(zip(target,peaks,owners)):
            if i not in allowed:continue
            lo=max(edges[j],t-6);hi=min(edges[j+1],t+7)
            if hi<=lo:continue
            feat=single(lp[lo:hi],k)
            frame=lp[t]
            phones.append(dict(i=i,phone=int(k),anchor=round(.0125+(l+t)*.02,5),
                  frame_defect=float(frame.max()-frame[k]),rank=int((frame>frame[k]).sum()),
                  vowel=int(TOKENS[k] in VOWELS),**feat))
    return allowed,phones
def candidates(row,q):
    allowed,phones=extract(row,q)
    by_phone=defaultdict(list);by_word=defaultdict(list)
    for v in phones:
        by_phone[v['phone']].append(v['competitor_advantage'])
        by_word[v['i']].append(v)
    medians={ph:np.median(a) for ph,a in by_phone.items()}
    out=[]
    for i,vs in by_word.items():
        evidence,win=allowed[i]
        for v in vs:
            v['relative']=float(v['competitor_advantage']-medians[v['phone']])
        strongest=max(vs,key=lambda v:v['competitor_advantage'])
        audible=bool(win and win[0]<=strongest['anchor']<=win[1])
        hit=strongest['competitor_advantage']>0
        already=evidence['suggest_replay']
        detail=dict(i=i,window=win,existing=already,audible=audible,anchor=strongest['anchor'],phone=TOKENS[strongest['phone']],
                 acoustic_rival=TOKENS[strongest['alternative']],allow_extra=bool(hit and audible and not already))
        x=np.array([v['competitor_advantage'] for v in vs])
        y=np.array([v['frame_defect'] for v in vs]);loss=np.array([v['loss'] for v in vs])
        relative=np.array([v['relative'] for v in vs])
        raw=[len(vs),x.max(),x.mean(),x.min(),np.sort(x)[-2] if len(x)>1 else x[0],
            (x>0).sum(),(x>0).mean(),y.max(),y.mean(),(y>0).sum(),loss.sum(),relative.max(),relative.mean(),
            max(v['alternate_advantage'] for v in vs),max(v['blank_advantage'] for v in vs),
            sum(v['rank'] for v in vs),strongest['vowel'],x[0],x[-1]]
        detail['measurements']=[float(v) for v in raw]
        out.append(detail)
    return out
def features(x):return x['measurements']
def select(items,prob,cut,measured):
    if len(items)!=len(prob) or not np.isfinite(prob).all():raise ValueError('prediction_count')
    opts=[(-p,v['i']) for v,p in zip(items,prob) if v['allow_extra'] and not v['existing'] and p>=cut]
    return [i for p,i in sorted(opts)[:int(measured*.15)]]

