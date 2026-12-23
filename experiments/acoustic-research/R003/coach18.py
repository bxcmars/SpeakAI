"""Research-only contextual retry. Keep the original grade for every previously supported clip."""
import sys,hashlib
from pathlib import Path
from context18 import qualified,follow,statistics
from edges18 import framed
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'runtime9'))
from score import load_file,quality,controlled_gain,main
from coach import Coach,inspect_text,verify_asr
from crop18 import crop_signal
class ContextCoach(Coach):
    def score(self,path,text,start=None,end=None):
        r=super().score(path,text,start,end)
        r['validity']='18a'
        alarm=r['reason']
        if not follow(alarm,start!=None and end!=None):return r
        x,bad=load_file(path,start,end)
        if bad:return r
        boosted=controlled_gain(x)[0]
        info=dict(initial_reason=alarm,promoted=False)
        r['additional_check']=info
        origin=float(start or 0.)
        parent=False
        if alarm=='insufficient_level_contrast':
            full,bad=load_file(path,maximum=45.)
            if bad or len(full)<=len(x):return r
            level,issue=quality(controlled_gain(full)[0])
            info['source_frame_contrast_db']=level['frame_contrast_db']
            if issue:return r
            parent=True
        decoded=framed(self.reader,boosted)
        report=statistics(decoded,text,len(x)/16000)
        info['reference_check']=report
        if not qualified(report):return r
        z=crop_signal(self,x,text,origin,parent)
        z.pop('_reference_support',None)
        if z['reason'] or z['research_score'] is None:
            info['independent_acoustic_block']=z['reason'];return r
        if parent and z['audio']['detected_speech_seconds']<len(x)/32000:
            info['independent_acoustic_block']='speech_less_than_half';return r
        check=inspect_text(text,decoded,len(x)/16000,origin)
        assert check['block'] is None and z['official_score'] is None
        info['promoted']=True
        check['asr_alert']=None
        info['source_quality']=parent
        return z|dict(content=check,additional_check=info,validity='18a')
if __name__=='__main__':main(ContextCoach,verify_asr)
