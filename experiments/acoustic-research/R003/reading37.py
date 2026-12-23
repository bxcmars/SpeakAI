"""Offline paragraph reader, retaining immutable R003.34 receipts as the control."""
from article_engine34 import HERE, V, digest, rd, time
from reading36 import Reader as ContextReader, signature as context_signature
from pauses35 import refine
from phones37 import evidence
from whole37 import supplement
ARTICLE='speakai-en-article-R003.37'
def signature():
    return context_signature()|{k:digest(HERE/k) for k in ('reading37.py','phones37.py','whole37.py','pauses35.py')}
class Reader(ContextReader):
    def __init__(self,device=None):
        super().__init__(device)
        self.fingerprints=signature()
    def details(self,row,t,original,beats,logits,start):
        result=super().details(row,t,original,beats,logits,start)
        result['pause_adjustments']=refine(result,t)
        result['phonetic_coverage']=evidence(row['document'],logits,self.lexicon,V,t.seconds)
        supplement(result)
        result['elapsed_seconds']=rd(time.perf_counter()-start)
        return result
    def process(self,x,text,bad=None):
        row=super().process(x,text,bad)
        row['model']=ARTICLE
        row['pause_measurement_version']=self.fingerprints['pauses35.py']
        row.setdefault('pause_adjustments',[])
        return row
