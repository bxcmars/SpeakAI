"""Waveform timing and prosody on the original 16-kHz sample clock. No total score."""
from pathlib import Path
import math,hashlib,sys
import numpy as np
from scipy.ndimage import binary_closing,median_filter
from article_text34 import normalize
HERE=Path(__file__).resolve().parent
RATE=16000
PRAAT='9a78f932269dff3b03467eecc46c36c2864be287a0d2f3d14db754ef805c9a0a'
def praat():
    src=HERE/'external/praat'
    p=src/'parselmouth.cp312-win_amd64.pyd'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=PRAAT:raise ValueError('unexpected_praat_module')
    if str(src) not in sys.path:sys.path.insert(0,str(src))
    import parselmouth
    if Path(parselmouth.__file__).resolve()!=p.resolve():raise ValueError('unexpected_praat_location')
    return parselmouth
def series(x):
    # 20 ms rectangular energy, 10 ms step, centred on each hop.
    s=np.pad(x,(160,320))
    windows=np.lib.stride_tricks.sliding_window_view(s,320)[::160][:1+len(x)//160]
    return 10*np.log10(np.mean(np.square(windows),axis=1)+1.e-12)
def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask.astype(np.int8),0])).reshape(-1,2)
def rd(x,nd=4):
    return float(round(float(x),nd)) if x is not None and np.isfinite(x) else None
def frac(a,b):return rd(a/b,5) if b else None
def win(a,b,duration,m=.4):
    return [rd(max(0.,a-m)),rd(min(duration,b+m))]
def semitones(f2,f1):
    return rd(12*math.log2(f2/f1),3) if f1 and f2 else None
class Tracks:
    def __init__(self,x,pitch=True):
        if x.ndim!=1 or len(x)<8000 or not np.isfinite(x).all():raise ValueError('invalid_track')
        self.n=len(x);self.seconds=len(x)/RATE
        self.db=series(x);self.clock=np.arange(len(self.db))*.01
        self.floor,self.upper=np.percentile(self.db,[10,95])
        self.cut=max(-71.,self.upper-32.,min(self.floor+7.5,self.upper-18.))
        quiet=median_filter(self.db,size=3)<self.cut
        # Ignore tiny transient spikes inside silence; keep leading and trailing quiet.
        quiet=binary_closing(np.pad(quiet,3,mode='edge'),structure=np.ones(3,bool))[3:-3]
        self.silence=[(rd(max(0.,(i-.5)*.01)),rd(min((j-.5)*.01,self.seconds))) for i,j in runs(quiet) if j-i>=12]
        self.voiced=np.zeros(len(self.db),dtype=bool)
        self.pt=np.empty(0);self.f0=np.empty(0)
        if pitch and self.upper>-68:
            pm=praat()
            # Use independent blocks for long recordings, retaining overlaps for the estimator.
            ts=[];f0=[]
            step=45*RATE
            for lo in range(0,len(x),step):
                hi=min(len(x),lo+step)
                a=max(0,lo-RATE);b=min(len(x),hi+RATE)
                snd=pm.Sound(x[a:b].astype(float),sampling_frequency=RATE)
                curve=snd.to_pitch_ac(time_step=.01,pitch_floor=65.,pitch_ceiling=500.)
                t=curve.xs()+a/RATE;v=curve.selected_array['frequency']
                sel=(t>=lo/RATE)&(t<hi/RATE)&(v>0)&(np.interp(t,self.clock,self.db)>self.cut)
                ts.append(t[sel]);f0.append(v[sel])
            self.pt=np.concatenate(ts);self.f0=np.concatenate(f0)
        self.tone_count=len(self.pt)
    def quiet(self,a,b,min_seconds=.12):
        return [(max(a,i),min(j,b)) for i,j in self.silence if min(b,j)-max(a,i)>=min_seconds-1.e-6]
    def voice(self,a,b):
        lo,hi=np.searchsorted(self.pt,[a,b])
        return self.pt[lo:hi],self.f0[lo:hi]
    def activity(self,a,b):
        lo,hi=np.searchsorted(self.clock,[a,b])
        yes=np.where(self.db[lo:hi]>self.cut)[0]
        if not len(yes):return None
        return (max(a,self.clock[lo+yes[0]]-.005),min(b,self.clock[lo+yes[-1]]+.005))
def prosody(track,a,b):
    tt,f=track.voice(a,b)
    enough=len(f)>=6
    p10,median,p90=np.percentile(f,[10,50,90]) if enough else (None,None,None)
    # End trend uses relative pitch and requires sustained voicing at both ends.
    change=None
    if enough:
        end=tt[-1]
        left=f[(tt>=end-.38)&(tt<end-.18)]
        right=f[tt>=end-.12]
        if len(left)>=4 and len(right)>=4 and b-end<.55:
            change=semitones(float(np.median(right)),float(np.median(left)))
    return dict(voiced_frames=len(f),median_hz=rd(median,2),p10_hz=rd(p10,2),p90_hz=rd(p90,2),
        span_st=semitones(p90,p10),ending_change_st=change,
        voiced_ratio=frac(len(f),max(1,round((b-a)*100))),status='observed' if enough else 'insufficient_voicing')
def boundary(t,lo,hi):
    if hi<lo:hi=lo
    intervals=t.quiet(max(0.,lo-.045),min(t.seconds,hi+.045))
    longest=max(intervals,key=lambda z:z[1]-z[0]) if intervals else None
    left=t.voice(max(0.,lo-.29),lo+.035)[1]
    right=t.voice(hi-.035,min(t.seconds,hi+.29))[1]
    reset=semitones(float(np.median(right)),float(np.median(left))) if min(len(left),len(right))>=5 else None
    return dict(anchor_gap_seconds=rd(hi-lo),quiet_seconds=rd(longest[1]-longest[0]) if longest else 0.,
        quiet_range_seconds=list(map(rd,longest)) if longest else None,pitch_reset_st=reset,
        replay_seconds=win(lo,hi,t.seconds,.45))
def word_pace(t,a,b,n,beats):
    active=t.activity(a,b)
    calc=None;artic=None;pause=0.;n_breaks=0;span=0.;npvi=None
    if active:
        lo,hi=active
        span=hi-lo
        gaps=t.quiet(lo,hi,.25)
        pause=sum(j-i for i,j in gaps);n_breaks=len(gaps)
        if n>0 and span>=.35 and span-pause>=.30:
            calc=60*n/span;artic=60*n/(span-pause)
        q=np.asarray([z for z in beats if lo<=z<=hi],float)
        intervals=np.diff(q)
        good=(intervals>=.065)&(intervals<=.85)
        if len(intervals)>2 and (good[1:]&good[:-1]).sum()>=2:
            diff=200*abs(np.diff(intervals))/np.maximum(1.e-6,intervals[1:]+intervals[:-1])
            npvi=rd(diff[good[1:]&good[:-1]].mean(),2)
    return dict(observed_tokens=n,active_span_seconds=rd(span),words_per_minute=rd(calc,2),
        excluding_pause_wpm=rd(artic,2),internal_pause_seconds=rd(pause),pause_count=n_breaks,
        pause_share=frac(pause,span),ctc_vowel_peaks=sum(a<=z<=b for z in beats),inter_vowel_npvi=npvi)
def plan(t):
    # Decode in overlapping windows; core boundaries coincide with the original 20 ms phone grid.
    n=t.n;cuts=[0];goal=18*RATE
    while n-cuts[-1]>23*RATE:
        lo=cuts[-1]
        preferred=(lo+goal)/RATE
        cand=np.arange(lo+14*RATE,min(lo+21*RATE,n-4*RATE)+1,320)
        cost=abs(cand/RATE-preferred)*1.3+np.maximum(0.,np.interp(cand/RATE,t.clock,t.db)-t.cut)
        for a,b in t.quiet(lo/RATE+13.,lo/RATE+21.5,.18):
            good=(cand/RATE>=a+.05)&(cand/RATE<=b-.05)
            cost[good]-=3+np.minimum(b-cand[good]/RATE,cand[good]/RATE-a)*3.
        cuts.append(int(cand[np.argmin(cost)]))
    cuts.append(n)
    return [(max(0,a-2*RATE),min(n,b+2*RATE),a,b) for a,b in zip(cuts,cuts[1:])]
def join_words(left,right,cut):
    """Stitch overlapping ASR by a shared timed word and neighbour agreement, not by deduplicating text."""
    center=lambda q:(q['start']+q['end'])/2
    candidates=[]
    for i in range(len(left)-1,-1,-1):
        if center(left[i])<cut-1.8:break
        for j,y in enumerate(right):
            if center(y)>cut+1.8:break
            x=left[i]
            if normalize(x['text'])!=normalize(y['text']) or abs(center(x)-center(y))>.32:continue
            context=sum(0<=i+k<len(left) and 0<=j+k<len(right) and
                normalize(left[i+k]['text'])==normalize(right[j+k]['text']) and
                abs(center(left[i+k])-center(right[j+k]))<.32 for k in [-2,-1,1,2])
            cost=abs((center(x)+center(y))*.5-cut)+3*abs(center(x)-center(y))-.26*context
            candidates.append((cost,i,j))
    if candidates:
        _,i,j=min(candidates)
        if center(left[i])<=cut:pp=left[:i+1]+right[j+1:]
        else:pp=left[:i]+right[j:]
    else:
        pp=[q for q in left if center(q)<cut]+[q for q in right if center(q)>=cut]
    if any(pp[i]['start']<pp[i-1]['start'] for i in range(1,len(pp))):
        pp=sorted(pp,key=lambda w:w['start'])
    return pp,dict(clock=rd(cut),anchored=bool(candidates),candidate_anchors=len(candidates))
def cut_between(t,left,right):
    mid=(left+right)*.5
    if right-left<=.1:return rd(max(.0,min(mid,t.seconds)))
    lo,hi=np.searchsorted(t.clock,[left+.035,right-.035])
    if hi<=lo:return rd(mid)
    near=abs(t.clock[lo:hi]-mid)/max(.08,right-left)
    delta=np.maximum(t.cut-5.,t.db[lo:hi])+8.*near
    return rd(t.clock[lo+np.argmin(delta)])
def crop(t,heard,start,stop):
    """Clip from half-open observed word indices. Do not include pauses of several seconds."""
    w1=heard[start];w2=heard[stop-1]
    left=w1.get('first_peak_s',w1['start'])
    right=w2.get('last_peak_s',w2['end'])
    if start:
        p=heard[start-1]
        cut=cut_between(t,p.get('last_peak_s',p['end']),left)
        lo=min(left,max(left-.32,cut))
    else:lo=max(0.,left-.40)
    if stop<len(heard):
        p=heard[stop];cut=cut_between(t,right,p.get('first_peak_s',p['start']))
        hi=max(right,min(right+.35,cut))
    else:hi=min(t.seconds,right+.45)
    return [rd(max(0.,lo)),rd(min(t.seconds,hi))]
def path_peaks(lp,phones,start_band,end_band,times,blank):
    # Centre penalty is flat around a plausible ASR interval. Phones can still move across a word join.
    n=len(phones);T=len(times);U=2*n+1
    if n==0 or T<n:return None
    sym=np.full(U,blank,int);sym[1::2]=phones
    buf=np.empty((3,U),np.float32);trace=np.empty((T,U),np.int8)
    prev=np.full(U+2,-1.e8,np.float32);prev[2]=0
    skip=np.full(U,-1.e8,np.float32)
    skip[3::2]=np.where(phones[1:]==phones[:-1],-1.e8,0.)
    cost=lp[:,sym]
    stretch=np.maximum(0.,np.maximum(start_band[None,:]-times[:,None]-.16,times[:,None]-end_band[None,:]-.17))
    cost[:,1::2]-=np.minimum(110.,stretch*17.+stretch**2*14.)
    for i in range(T):
        buf[0]=prev[2:]
        buf[1]=prev[1:-1]
        buf[2]=prev[:-2]+skip
        trace[i]=buf.argmax(0)
        prev[2:]=buf.max(0)+cost[i]
    j=U-2+prev[-2:].argmax()
    if prev[j+2]<-1.e7:return None
    peaks=np.full(n,-1,int)
    for i in range(T-1,-1,-1):
        if j%2==1:
            v=j//2;phone=phones[v]
            if peaks[v]<0 or lp[i,phone]>lp[peaks[v],phone]:peaks[v]=i
        j-=trace[i,j]
    if (peaks<0).any():return None
    return peaks
def acoustic_time(logits,heard,lexicon,blank,t):
    from scipy.special import log_softmax
    if not len(logits):return []
    lp=log_softmax(logits.astype('float32'),axis=-1)
    greedy=np.argmax(lp,axis=-1)
    times=np.arange(len(lp))*.02+.0125
    choose=(greedy!=blank)&(greedy!=np.r_[-1,greedy[:-1]])
    vowels=np.isin(greedy,[0,1,2,3,4,5,10,11,12,16,17,24,25,32,33])
    beats=[]
    for x in times[choose&vowels]:
        if (not beats or x-beats[-1]>.06) and x<t.seconds:beats.append(rd(x))
    if not heard:return beats
    for item in heard:item['timing']='asr_estimate'
    for _,_,a,b in plan(t):
        indices=[i for i,w in enumerate(heard) if a/RATE<=(w['start']+w['end'])/2<b/RATE]
        if not indices:continue
        ll=max(0,indices[0]-3);rr=min(len(heard),indices[-1]+4)
        ph=[];owner=[]
        for i in range(ll,rr):
            name=heard[i]['text'].upper()
            seq=lexicon.get(name,lexicon.get(normalize(name).upper(),[]))
            if not seq:continue
            ph.extend(seq);owner.extend([i]*len(seq))
        if not ph:continue
        l,r=np.searchsorted(times,[heard[ll]['start']-.48,heard[rr-1]['end']+.48])
        lower=np.array([heard[i]['start'] for i in owner])
        upper=np.array([heard[i]['end'] for i in owner])
        ph=np.array(ph);owner=np.array(owner)
        loc=path_peaks(lp[l:r],ph,lower,upper,times[l:r],blank)
        if loc is None:continue
        loc+=l
        for i in indices:
            sub=(owner==i)
            if not sub.any():continue
            peak=loc[sub];expected=ph[sub]
            support=(greedy[peak]==expected)
            x=heard[i];x['ctc_support']=int(support.sum())
            x['dictionary_phones']=int(len(peak))
            first=rd(times[peak[0]]);last=rd(times[peak[-1]])
            acoustic=bool(support.any() and first>=x['start']-.59 and last<=x['end']+.59 and first<=x['end']+.32)
            if acoustic:
                x.update(first_peak_s=first,last_peak_s=last,timing='estimated_phone_peaks')
    return beats
