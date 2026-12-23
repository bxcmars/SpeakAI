"""Offline model entry. ASR can veto an unsupported reference. It cannot assign or modify a numeric grade."""
from __future__ import annotations
from score import Scorer,VERSION,load_file,split_text
from recognizer import Parakeet,ROOT,verify_asr
from reading import compare
from level import controlled_gain
from gate7 import decode_gate,veto
ASR_ID='parakeet-tdt-0.6b-v2-sherpa-int8'
def withhold(row,reason):
    r={**row,'state':'withheld','reason':reason,'research_score':None,'official_score':None}
    r.pop('development_error_band_90',None)
    return r
def inspect_text(text,recognized,duration,offset=0.):
    words=recognized['words']
    check=compare(text,words,duration)
    for item in check['issues']:
        if item['replay_seconds'] is not None:
            item['replay_seconds']=[round(a+offset,4) for a in item['replay_seconds']]
    entries=[{'word':v['text'],'start':round(v['start']+offset,4) if v['start'] is not None else None,
           'end':round(v['end']+offset,4) if v['end'] is not None else None} for v in words]
    return dict(engine=ASR_ID,recognized=recognized['transcript'],estimated_word_intervals=entries,**check)
class Coach(Scorer):
    def __init__(self,device=None):
        super().__init__(device)
        self.reader=Parakeet()
    def score(self,path,text,start=None,end=None):
        x,bad=load_file(path,start,end)
        if bad:return self.result()|dict(reason=bad)
        origin=float(start or 0)
        r=super().score_signal(x,text,origin)
        consistency=r.pop('_reference_support',0.)
        if r['reason'] not in [None,'review_reading_against_reference','coverage_requires_review']:return r
        check=inspect_text(text,self.reader(controlled_gain(x)[0]),len(x)/16000,origin)
        check.update(decode_gate(check['block'],consistency,self.match['cuts']))
        if not r['reason'] and check['block']:r=withhold(r,check['block'])
        return r|dict(content=check)
    def sentences(self,path,text):
        r=super().sentences(path,text)
        if not r['segments']:return r
        x,bad=load_file(path,maximum=45.)
        if bad:return self.result()|dict(reason=bad)
        decoded=self.reader(controlled_gain(x)[0])
        check=inspect_text(text,decoded,len(x)/16000)
        for j,(z,ref) in enumerate(zip(r['segments'],split_text(text))):
            a,b=z['source_range_seconds']
            ww=[w for w in decoded['words'] if w.get('start') is not None and w.get('end') is not None and a<=(w['start']+w['end'])/2<b]
            evidence=compare(ref,ww,len(x)/16000)
            q=z.pop('_reference_support',0.)
            failure=check['block'] or decode_gate(evidence['block'],q,self.match['cuts'])['block']
            if not z['reason'] and failure:r['segments'][j]=withhold(z,failure)
        return r|dict(content=check)
if __name__=='__main__':
    from score import main
    main(Coach,verify_asr)

