"""Assemble a self-contained local candidate. Never change the recorded runtime7."""
from pathlib import Path
import ast
D=Path(__file__).resolve().parent
S=D/'templates7';T=D/'templates8'
T.mkdir(exist_ok=True)
def save(name,code):
    ast.parse(code)
    target=T/name
    if target.exists():assert target.read_text('utf-8-sig')==code
    else:target.write_text(code,encoding='utf8')
for f in ['coach.py','level.py','gate7.py','reading.py','recognizer.py']:
    save(f,(S/f).read_text('utf-8-sig'))
s=(S/'score.py').read_text('utf-8-sig')
for a,b in [
    ('from level import controlled_gain,flat_peak_fraction','from level import controlled_gain,flat_peak_fraction\nfrom capacity8 import sparse_guard,voice_evidence,adjust'),
    ('        voice=self.speech.describe(signal)','        frames=self.speech.frames(signal)\n        voice=self.speech.describe(signal,frames)'),
    ("        z['risk']=np.column_stack([forest(m,features) for m in self.risk])","""        z['risk']=np.column_stack([forest(m,features) for m in self.risk])
        z['voice_cap']=sparse_guard(voice_evidence(signal,frames,z['tar']),self.config['speech_guard'])[0]
        info['activity_limit']=round(float(z['voice_cap']),3)"""),
    ('        return score,word_signal(features[2]),float(features[-1])',"""        corrected=adjust(score,float(features[-1]),float(z['voice_cap']))
        return float(corrected),word_signal(features[2]),float(features[-1])""")]:
    assert s.count(a)==1,a
    s=s.replace(a,b)
save('score.py',s)
for f in ['capacity8.py','signal8.py']:save(f,(D/f).read_text('utf-8-sig'))

