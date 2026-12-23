"""Restricted interference repair and independent review-only locations for whole English articles."""
from article_engine34 import HERE, digest, rd, time
from reading38 import Reader as VoiceReader,signature as voice_signature
from recovery39 import attach
from line39 import clean
ARTICLE='speakai-en-article-R003.39'
def signature():
    return voice_signature()|{k:digest(HERE/k) for k in ('reading39.py','line39.py','recovery39.py')}
class Reader(VoiceReader):
    def __init__(self,device=None):
        super().__init__(device)
        self.fingerprints=signature()
    def process(self,x,text,bad=None):
        tic=time.perf_counter()
        row=super().process(x,text,bad)
        reason=row.get('reason')
        if (reason=='insufficient_level_contrast' and not bad and x is not None and
                len(row.get('document',{}).get('sentences',[]))>1):
            correction=clean(x,reason)
            if correction:
                y,info=correction
                trial=super().process(y,text)
                info.update(original_state=row['state'],original_audio=row['audio'],second_state=trial['state'],
                    second_reason=trial['reason'],waveform_replaced=False,applied=False)
                # A correction can be used only after full fresh checks and independent speech evidence.
                if trial.get('overview') and trial.get('phonetic_coverage',{}).get('status')=='measured':
                    info['applied']=True
                    row=trial
                row['interference_check']=info
        row['model']=ARTICLE
        row['review_only_sentences']=attach(row)
        if row.get('overview'):row['elapsed_seconds']=rd(time.perf_counter()-tic)
        return row
