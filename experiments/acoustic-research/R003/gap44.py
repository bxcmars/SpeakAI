"""Is the model's acoustic time grid even large enough to hold all missing phonetic labels?"""
from math import floor,isfinite
from scope41 import ensure
def budget(r,indices):
    ensure(indices and list(indices)==list(range(indices[0],indices[-1]+1)) and 0<=indices[0]<=indices[-1]<len(r['sentences']),'not_a_contiguous_omission')
    start=r['sentences'][indices[0]]['first'];stop=r['sentences'][indices[-1]]['stop']
    anchors={w['index']:w for g in r['segments'] for w in g['word_evidence'] if w['index'] in (start-1,stop)}
    dur=r['audio']['seconds']
    lo=0. if not start else anchors.get(start-1,{}).get('last_peak_s')
    hi=dur if stop==len(r['document']['words']) else anchors.get(stop,{}).get('first_peak_s')
    units=[r['phonetic_coverage']['sentences'][i] for i in indices]
    n=sum(q['expected'] for q in units);hits=sum(q['support'] for q in units);unknown=sum(q['unknown'] for q in units)
    out=dict(supports_gap=False,evidence='insufficient_time_anchors',expected_phones=n,hits=hits,
          unknown_words=unknown,anchor_seconds=[lo,hi],device_margin_per_side_s=.04,frame_s=.02,frame_upper_bound=None)
    if lo is None or hi is None or not (0<=lo<hi<=dur+.001 and isfinite(hi)):return out
    # Count both possible endpoint frames, allowing full device error even at the edge of a file.
    capacity=floor((hi-lo+.08+.0002)/.02)+1
    out.update(frame_upper_bound=capacity)
    if n<6 or hits*7>=n or unknown*5>stop-start or any(q['expected']>=6 and q['support']*2>=q['expected'] for q in units):
        return out|dict(evidence='insufficient_or_conflicting_phone_evidence')
    if capacity>=n:return out|dict(evidence='plausible_time_span')
    return out|dict(supports_gap=True,evidence='shorter_than_ctc_capacity')
