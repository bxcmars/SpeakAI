"""Read-only observer for the continuous probabilities behind two R003.9 review flags.
The frozen scorer, its returned dictionary, and the R003.40/42 receipt remain unchanged.
"""
from pathlib import Path
from passage_records import digest,read_back
import json
def token(seg):
    return (seg['reference'],round(seg['source_range_seconds'][0]*16000),round(seg['source_range_seconds'][1]*16000))
def capture_head(original):
    from score import Scorer
    class Tap:
        def __init__(self,source):
            self.original=source;self.seen={}
        def __getattr__(self,k):return getattr(self.original,k)
        def estimate(self,z,*args):
            ans=self.original.estimate(z,*args)
            self.sample=dict(review=list(map(float,ans[1])),phone=list(map(float,z['risk'][:,1])),
                             cutoff=float(self.original.config['review_cut']))
            return ans
        def score_signal(self,signal,text,offset=0.):
            self.sample=None
            r=Scorer.score_signal(self,signal,text,offset)
            if r.get('research_score') is not None:
                key=(text,round(offset*16000),round(offset*16000)+len(signal))
                if key in self.seen:raise ValueError('ambiguous_capture')
                self.seen[key]=self.sample|dict(local_score=r['research_score'])
            return r
    return Tap(original)
def observe(device,wav,text,version,prev=None):
    from reading42 import Reader
    from passage import assess
    from passage42 import check
    from article_engine34 import torch
    versions=check()
    engine=Reader(device)
    if engine.device=='cuda':
        engine.head=capture_head(engine.head)
    answer=assess(engine,wav,text,version,prev)
    answer.update(verification=versions)
    if engine.device=='cuda':
        receipt=Path(answer['receipt']);r=read_back(receipt)['measurement']
        entries={}
        for g in r['segments']:
            if g['research_score'] is None:continue
            info=engine.head.seen[token(g)]
            if info['local_score']!=g['research_score'] or len(info['review'])!=g['stop']-g['first']:
                raise ValueError('missing_confidence')
            entries[str(g['index'])]=info
        item=dict(original_sha256=digest(receipt),collector=digest(Path(__file__)),data=entries)
        with receipt.with_name('cue-source.json').open('x',encoding='utf8') as f:json.dump(item,f,allow_nan=False)
        answer['peak_torch_MiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
    return answer
if __name__=='__main__':
    from inspect42 import S,metadata
    m=metadata();dst=S/'captured-cuda.json'
    if dst.exists():raise FileExistsError(dst)
    res=observe('cuda',S/'trial.wav',(S/'reference.txt').read_text('utf8'),m['version'])
    with dst.open('x',encoding='utf8') as f:json.dump(res,f,ensure_ascii=False,allow_nan=False,indent=1)
    print(res['receipt'],res['processing'],res['peak_torch_MiB'])
