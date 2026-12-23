"""Whole reading engine. R003.34 remains immutable for its original held-out comparison."""
from article_engine34 import Reader as FrozenReader, signature as frozen_signature, digest, HERE
from contextual36 import attach

ARTICLE='speakai-en-article-R003.36'
def signature():
    return frozen_signature()|{name:digest(HERE/name) for name in ('contextual36.py','reading36.py')}
class Reader(FrozenReader):
    def __init__(self,device=None):
        super().__init__(device)
        self.fingerprints=signature()
    def details(self,row,t,original,beats,logits,start):
        row['contextual_spoken_forms']=attach(row,t.seconds)
        return super().details(row,t,original,beats,logits,start)
    def process(self,x,text,bad=None):
        row=super().process(x,text,bad)
        row['model']=ARTICLE
        return row
