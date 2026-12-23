"""Audio validity refinement on explicit cropped excerpts and alternate ASR check. No score input."""
def contextual_quality(reason,parent_passed):
    return None if reason=='insufficient_level_contrast' and parent_passed else reason
def qualified(v):
    edits=v['extra']+v['miss']+v['sub']
    return (v['block'] is None and v['outside']==0 and v['n']>=3 and v['match']>=3 and
            v['match']+v['miss']+v['sub']==v['n'] and 0<=edits<=1)
def follow(reason,has_parent):
    return reason in ('no_spoken_words','possible_incomplete_reading') or (has_parent and reason=='insufficient_level_contrast')
def statistics(s,t,n):
    from reading import alignment,split,compare
    from collections import Counter
    a=split(t);b=[v['text'] for v in s['words']]
    err=Counter(c[0] for c in alignment(a,b))
    return dict(block=compare(t,s['words'],n)['block'],n=len(a),match=err['match'],miss=err['omission'],
        extra=err['addition']+err['repeat'],sub=err['substitution'],outside=s['outside'])
def build():
    from pathlib import Path
    import hashlib,textwrap
    d=Path(__file__).resolve().parent
    p=d/'runtime9/score.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='7b490dbbd5dd963f35aed2aa1daeb2bc2fe2674c9228cd5db7663a4d51b7f6a1'
    x=textwrap.dedent('    def score_signal'+p.read_text('utf8').split('    def score_signal',1)[1].split('def main(',1)[0])
    assert x.count('info,bad=quality(signal)')==1
    x=x.replace('def score_signal(self,signal,text,offset=0.):','def crop_signal(self,signal,text,offset,parent_passed):')
    x=x.replace('info,bad=quality(signal)','info,bad=quality(signal)\n    bad=contextual_quality(bad,parent_passed)')
    x='"""Derived without change to any neural input from the locked runtime9 score_signal."""\nfrom context18 import contextual_quality\nfrom score import *\n'+x
    target=d/'crop18.py'
    if target.exists():assert target.read_text('utf8')==x
    else:target.write_text(x,'utf8')
if __name__=='__main__':build()
