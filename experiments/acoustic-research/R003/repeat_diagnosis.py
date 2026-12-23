"""Compare learner same-text excerpts and their context. Ordering by observed delta is descriptive only."""
import numpy as np,json,sys
from pathlib import Path
from collections import defaultdict
out=Path(__file__).resolve().parent
def groups(runtime):
    d=defaultdict(list)
    for t in (out/f'runtime{runtime}_learners_cuda.jsonl').read_text('utf8').splitlines():
        x=json.loads(t)
        d[x['actor']+'-'+x['statement']].append(x)
    assert len(d)==72 and all(len(z)==2 for z in d.values())
    return d
def delta(pair):
    a,b=pair
    if a['research_score'] is None or b['research_score'] is None:return np.nan
    return b['research_score']-a['research_score']
if __name__=='__main__':
    releases=[groups(v) for v in sys.argv[1:]]
    current=releases[-1]
    for k in sorted(current.keys(),key=lambda k:-np.nan_to_num(abs(delta(current[k]))))[:10]:
        print(k,'diff',np.round([delta(d[k]) for d in releases],2))
        for x in current[k]:
            print(' ',x['research_score'],x['audio']['seconds'],x['audio']['detected_speech_seconds'],
              [w['word'] for w in x['word_evidence'] if w['suggest_replay']],x['content']['recognized'],np.round([x['word_evidence'][0]['first_peak_s']-x['start'],x['end']-x['word_evidence'][-1]['last_peak_s']],2))
    for phrase in sorted(set(v[0]['statement'] for v in current.values())):
        print(phrase)
        for d in releases:
            dd=np.array([delta(v) for v in d.values() if v[0]['statement']==phrase])
            print(len(dd),np.nanpercentile(abs(dd),[50,95,100]).round(2),np.nansum(abs(dd)>8))

