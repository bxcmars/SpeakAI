"""Integrated whole-reading candidate. The short-utterance acoustic model stays at R003.9."""
from article_engine34 import HERE, BLANK, digest
from reading39 import Reader as InterferenceReader, signature as previous_signature
from crosspause40 import adjust
ARTICLE='speakai-en-article-R003.40'
def signature():
    return previous_signature()|{k:digest(HERE/k) for k in ('reading40.py','crosspause40.py')}
class Reader(InterferenceReader):
    def __init__(self,device=None):
        super().__init__(device)
        self.fingerprints=signature()
    def decode(self,t,x):
        raw,joints,windows,beats,logits=super().decode(t,x)
        adjust(raw,logits,t,self.lexicon,BLANK)
        return raw,joints,windows,beats,logits
    def process(self,x,text,bad=None):
        row=super().process(x,text,bad)
        row['model']=ARTICLE
        row['boundary_adjustments']=[w['boundary_adjustment'] for w in row.get('raw_asr_words',row.get('observed',[])) if 'boundary_adjustment' in w]
        return row
