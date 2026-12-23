"""Conservative pause evidence correction. No grades, ASR matches or eligibility decisions change."""
from article_signal34 import boundary,rd,Tracks,win
import numpy as np
def anchors(r):
    lookup={w['observed_index']:w for f in r.get('segments',[]) for w in f.get('word_evidence',[])}
    for j,edge in enumerate(r.get('transitions',[])):
        if edge['kind']=='skip_context' or 'original' in edge:continue
        a=r['sentences'][edge['previous']]['last_observed']
        b=r['sentences'][edge['following']]['first_observed']
        if b!=a+1:continue
        w=r['observed'][a];z=r['observed'][b]
        if 'last_peak_s' in w and 'first_peak_s' in z:continue
        lo=w.get('last_peak_s',lookup.get(a,{}).get('last_peak_s'))
        hi=z.get('first_peak_s',lookup.get(b,{}).get('first_peak_s'))
        if lo is None or hi is None or hi-lo<.17:continue
        if not (w['start']-.35<=lo<=w['end']+.35 and z['start']-.35<=hi<=z['end']+.35):continue
        yield j,lo,hi
def refine(r,t):
    changed=[]
    for j,lo,hi in anchors(r):
        prev=r['transitions'][j]
        direct=boundary(t,lo,hi)
        if direct['quiet_seconds']<.16 or direct['quiet_seconds']<prev['quiet_seconds']+.065:continue
        a,b=direct['quiet_range_seconds']
        if a-lo>.48 or hi-b>.48:continue
        r['transitions'][j]={**prev,**direct,'original':prev,'basis':'local_phone_peaks_and_quiet_waveform',
              'anchors_seconds':[rd(lo),rd(hi)]}
        changed.append(j)
        for p in r.get('pauses',[]):
            if a<=sum(p['range_seconds'])/2<=b:
                p.update(position=prev['kind'],following_sentence=prev['following'])
    if changed:
        values=[q['quiet_seconds'] for q in r['transitions'] if q['kind']!='skip_context']
        v=np.percentile(values,[0,10,50,90])
        r['overview']['cross_sentence_pauses']=dict(count=len(values),minimum=rd(v[0],2),p10=rd(v[1],2),median=rd(v[2],2),p90=rd(v[3],2))
    return changed
def supplemental(r,x):
    if next(anchors(r),None) is None:return []
    return refine(r,Tracks(x*10**(r['audio']['gain_db']/20.)))
def adjust_record(r,wav):
    if next(anchors(r),None) is None:return []
    from score import load_file,controlled_gain
    x,bad=load_file(wav,maximum=1200.)
    if bad:raise ValueError('audio_changed')
    return refine(r,Tracks(controlled_gain(x)[0]))
