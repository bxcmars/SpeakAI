"""Keep the existing local voice activity computation, without running a second network pass."""
from contextvars import ContextVar
import time
from article_engine34 import digest,HERE,rd
from reading37 import Reader as PhoneReader,signature as phone_signature
from speechpauses38 import extend

ARTICLE='speakai-en-article-R003.38'
def signature():
    return phone_signature()|{k:digest(HERE/k) for k in ('reading38.py','speechpauses38.py')}

class VoiceTrack:
    """Only the article reader uses this instance. The local scorer keeps the underlying Voice."""
    def __init__(self,original):
        self.original=original
        self.current=ContextVar('article_voice',default=None)
    def frames(self,x):
        v=self.original.frames(x)
        self.current.set(v)
        return v
class Reader(PhoneReader):
    def __init__(self,device=None):
        super().__init__(device)
        self.speech=VoiceTrack(self.speech)
        self.fingerprints=signature()
    def process(self,x,text,bad=None):
        start=time.perf_counter()
        token=self.speech.current.set(None)
        try:
            row=super().process(x,text,bad)
            row['model']=ARTICLE
            if row.get('overview'):
                track=self.speech.current.get()
                if track is None:raise ValueError('speech_track_unavailable')
                extend(row,track)
                row['elapsed_seconds']=rd(time.perf_counter()-start)
            return row
        finally:self.speech.current.reset(token)
