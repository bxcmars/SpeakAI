"""Research-only article measurement with a local R003.9 acoustic model and a separate content path."""
from pathlib import Path
import sys,os,hashlib,math,time,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'runtime9'))
from score import policy,load_file,quality,controlled_gain,VERSION,ROOT_DIGEST,verify,reference_check,torch
from recognizer import Parakeet,verify_asr,ROOT
from coach import Coach,inspect_text,decode_gate,ASR_ID
from stack import BLANK,V,lexicon,Neutral,Voice
from article_text34 import parse,align,partition,normalize
from article_signal34 import Tracks,plan,join_words,crop,prosody,boundary,word_pace,acoustic_time,rd,frac,win,RATE
sys.addaudithook(policy)
ARTICLE='speakai-en-article-R003.34'
RULE='whole_reading_independent_validation_pending'
def clock_words(items,offset,duration,ordinal):
    result=[]
    for i,u in enumerate(items):
        start,end=u.get('start'),u.get('end')
        interpolated=False
        if start is None or end is None:
            j=i
            while j and items[j-1].get('end') is None:j-=1
            k=i+1
            while k<len(items) and items[k].get('start') is None:k+=1
            low=items[j-1]['end'] if j else 0.
            high=items[k]['start'] if k<len(items) else duration
            interval=max(.02,(high-low)/(k-j))
            start=low+(i-j)*interval;end=start+interval;interpolated=True
        if not all(math.isfinite(v) for v in [start,end]):raise ValueError('invalid_timestamp')
        start=min(max(0.,float(start)),duration-.001)
        end=min(duration,max(start+.001,float(end)))
        result.append(dict(text=u['text'].lower().replace('’',"'"),start=rd(start+offset),
             end=rd(end+offset),window=ordinal,interpolated=interpolated))
    return sorted(result,key=lambda z:z['start'])
def assemble(seq,t):
    total=(t.n-400)//320+1
    if total<=0:raise ValueError('invalid_ctc_duration')
    width=seq[0][1].shape[1]
    if width<=max(V.values()):raise ValueError('ctc_vocabulary_incompatible')
    v=np.zeros((total,width),np.float32)
    done=np.zeros(total,bool)
    for (a,b,c,d),q in seq:
        i=c//320;j=min(d//320,total)
        sub=q[i-a//320:j-a//320]
        if len(sub)!=j-i or not np.isfinite(sub).all():raise ValueError('ctc_grid_mismatch')
        v[i:j]=sub;done[i:j]=True
    if not done.all():raise ValueError('ctc_clock_gap')
    return v
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def signature():
    return {p.name:digest(p) for p in sorted(HERE.glob('article_*34.py'))}
class Reader:
    def __init__(self,device=None,locate_only=False):
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(2)
        if self.device=='cuda':torch.cuda.set_per_process_memory_fraction(.76)
        if locate_only:
            verify()
            self.head=None;self.asr=Parakeet()
            self.hub=Neutral(self.device);self.speech=Voice()
        else:
            self.head=Coach(self.device)
            self.asr=self.head.reader;self.hub=self.head.hub;self.speech=self.head.speech
        self.lexicon=lexicon()
        self.fingerprints=signature()
    def read(self,path,text):
        x,bad=load_file(path,maximum=1200.)
        src=digest(path) if Path(path).is_file() else None
        item=self.process(x,text,bad)
        item.update(wave_sha256=src)
        return item
    def decode(self,t,x):
        frames=[];spoken=[];joints=[];windows=[]
        for i,part in enumerate(plan(t)):
            a,b,c,d=part;sig=x[a:b]
            z=self.asr(sig)
            cand=clock_words(z['words'],a/RATE,len(sig)/RATE,i)
            if i:
                spoken,joint=join_words(spoken,cand,c/RATE)
                joints.append(joint)
            else:spoken=cand
            # Acoustics never depend on a transcript confidence or on a matching percentage.
            q,h=self.hub(sig)
            del h
            frames.append((part,q))
            windows.append(dict(source_seconds=[rd(a/RATE),rd(b/RATE)],core_seconds=[rd(c/RATE),rd(d/RATE)],
                                observed_words=len(cand)))
        logits=assemble(frames,t)
        beats=acoustic_time(logits,spoken,self.lexicon,BLANK,t)
        return spoken,joints,windows,beats,logits
    def process(self,x,text,bad=None):
        start=time.perf_counter()
        row=dict(schema=1,model=ARTICLE,acoustic_version=VERSION,acoustic_inventory=ROOT_DIGEST,
            recognizer=ASR_ID,recognizer_inventory=ROOT,device=self.device,code=self.fingerprints,
            state='withheld',scope='whole_reading',reason=bad,official_score=None,
            research_score=None,whole_score=None,whole_score_reason=RULE,segments=[],sentences=[],transitions=[])
        try:doc=parse(text)
        except ValueError as e:return row|dict(reason=str(e))
        row['document']=doc
        if bad:return row
        if x is None or x.ndim!=1 or not 8000<=len(x)<=1200*RATE or not np.isfinite(x).all():
            return row|dict(reason='invalid_audio_or_duration')
        original=x
        x,gain=controlled_gain(x)
        info,bad=quality(x)
        info.pop('internal_low_energy_intervals',None)
        info['gain_db']=rd(gain,3);info['input_rms_dbfs']=rd(info['rms_dbfs']-gain,2)
        row['audio']=info
        if bad:return row|dict(reason=bad)
        vad=self.speech.frames(x)
        info['detected_speech_seconds']=rd(min(len(x)/RATE,.032*float(sum(vad>=.5))))
        if info['detected_speech_seconds']<.24:return row|dict(reason='insufficient_speech')
        t=Tracks(x)
        spoken,joints,windows,beats,logits=self.decode(t,x)
        info['quiet_threshold_dbfs']=rd(t.cut,2)
        from article_text34 import spoken_forms
        raw=spoken
        spoken,changes=spoken_forms(doc,raw)
        textcheck=align(doc,spoken,t.seconds)
        row['spoken_forms']=changes
        row['raw_asr_count']=len(raw)
        if changes:row['raw_asr_words']=raw
        row.update(observed=spoken,joins=joints,windows=windows,content=textcheck)
        row['analysis_seconds']=rd(time.perf_counter()-start)
        if not textcheck['supported']:
            return row|dict(reason='missing_transcript' if not spoken else 'reference_not_supported')
        if self.head is None and not getattr(self,'measure_timing',False):
            return row|dict(reason='timing_only',state='alignment_diagnostic')
        return self.details(row,t,original,beats,logits,start)
    def details(self,row,t,original,beats,logits,start):
        from article_detail34 import details
        return details(self,row,t,original,beats,logits,start,BLANK)
if __name__=='__main__' and sys.argv[1:] == ['clock']:
    from run_chain import full_rows
    engine=Reader(locate_only=True)
    for k,path,text,flag in full_rows('local'):
        if k not in ('R01','R02','R03','R04','R05','R06'):continue
        v=engine.read(path,text)
        print(k,v['state'],v['reason'],v.get('analysis_seconds'),[(q['kind'],q['reference_indices'],q['heard'],q['replay_seconds']) for q in v.get('content',{}).get('events',[])],flush=True)
        if k=='R01':print([(w['text'],w['start'],w.get('first_peak_s'),w.get('last_peak_s')) for w in v['observed']],flush=True)
