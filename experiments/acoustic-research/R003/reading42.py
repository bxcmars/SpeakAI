"""R003.40 with long-only exact traceback. R003.40 results are retained on its original domain."""
from reading40 import Reader as Standard, signature as standard_signature
from article_engine34 import V,digest,HERE
from whole37 import supplement
from long_phonetic42 import measure,trace_budget
import time
ARTICLE='speakai-en-article-R003.42-long'
def signature():
    return standard_signature()|{f:digest(HERE/f) for f in ('reading42.py','long_phonetic42.py')}
class Reader(Standard):
    def details(self,row,t,original,beats,logits,start):
        result=super().details(row,t,original,beats,logits,start)
        p=result['phonetic_coverage']
        if p['status']!='sequence_too_long':return result
        tic=time.perf_counter()
        fresh=measure(row['document'],logits,self.lexicon,V,t.seconds)
        if any(fresh[k]!=p[k] for k in ('expected','observed','unknown_words')):raise ValueError('inconsistent_phone_count')
        result['phonetic_coverage']=fresh
        result['long_alignment']=dict(source_status=p['status'],algorithm='exact_checkpointed_affine_gap_v1',
           memory=trace_budget(p['expected'],p['observed']),elapsed_seconds=round(time.perf_counter()-tic,5))
        supplement(result)
        result['elapsed_seconds']=round(time.perf_counter()-start,4)
        return result
    def process(self,x,text,bad=None):
        r=super().process(x,text,bad)
        if r.get('long_alignment'):
            r['model']=ARTICLE
            r['code']=signature()
        return r
