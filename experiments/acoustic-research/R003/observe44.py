"""Record unaltered R003.9 outputs concurrently with the existing cue observer. No second sound pass."""
from capture43 import capture_head
from bridge44 import clip_key,source_key,ensure
from passage import local,read_back,assess,digest
from passage42 import check
from decision43 import versions,write_once
from pathlib import Path
import json,wave
def collect(original):
    from score import Scorer
    class Observe:
        def __init__(self,source):
            self.source=source;self.rows={};self.latest=None
        def __getattr__(self,k):return getattr(self.source,k)
        def project(self,z,zipx,word,alt):
            ans=self.source.project(z,zipx,word,alt)
            g,w,o,ph,c,aux=ans
            self.latest=dict(pred=g.tolist(),word=w.tolist(),ordinal=o.tolist(),phones=ph.tolist(),wi=z['wi'].tolist(),
                  completion=float(c),cap=float(z['voice_cap']),aux=aux.tolist())
            return ans
        def estimate(self,z,*args):return Scorer.estimate(self,z,*args)
    class Combined:
        def __init__(self,src):
            self.obs=Observe(src);self.cues=capture_head(self.obs)
        def __getattr__(self,k):return getattr(self.cues,k)
        def score_signal(self,signal,text,offset=0.):
            self.obs.latest=None
            v=self.cues.score_signal(signal,text,offset)
            if v.get('research_score') is not None:
                k=clip_key(text,offset,len(signal))
                ensure(k in self.cues.seen and self.obs.latest is not None and k not in self.obs.rows,'ambiguous_clip')
                self.obs.rows[k]=self.obs.latest|dict(short=v['research_score'])
            return v
        def extract(self,r,wav):
            cues={};features={}
            if any(g['research_score'] is not None for g in r['segments']):
                with wave.open(str(wav),'rb') as f:
                    ensure(f.getframerate()==16000,'sample_rate')
                    samples=f.getnframes()
                for g in r['segments']:
                    if g['research_score'] is None:continue
                    key=source_key(g,samples);index=str(g['index'])
                    ensure(key in self.cues.seen and key in self.obs.rows and index not in cues,'missing_observed_segment')
                    v=self.cues.seen[key];value=self.obs.rows[key]
                    ensure(v['local_score']==value['short']==g['research_score'] and len(v['review'])==g['stop']-g['first'],'unexpected_projected_score')
                    cues[index]=v;features[index]=value
            return cues,features
    return Combined(original)
def observe(wav,text,version,prior=None,device=None,engine=None):
    from reading42 import Reader
    from article_engine34 import torch
    versions_checked=check()
    wav=local(wav)
    if engine is None:engine=Reader(device)
    original=engine.head
    try:
        engine.head=collect(original)
        out=assess(engine,wav,text,version,prior)
        path=Path(out['receipt']);rec=read_back(path)
        cues,table=engine.head.extract(rec['measurement'],wav)
    finally:engine.head=original
    if engine.device=='cuda':
        packet=dict(original_sha256=digest(path),collector=versions()['capture43.py'],data=cues,entry_observer=digest(Path(__file__)))
        write_once(path.with_name('cue-source.json'),json.dumps(packet,allow_nan=False))
        out['peak_torch_MiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
    out.update(verification=versions_checked)
    return out,rec,table
