"""Silero speech gaps (32 ms), distinct from frame-level energy dips. No change to scores or support."""
import numpy as np
FRAME=.032
def intervals(probabilities):
    values=np.asarray(probabilities,float)
    if values.ndim!=1 or not np.isfinite(values).all() or (values<0).any() or (values>1.0001).any():raise ValueError('invalid_speech_probability')
    # Hysteresis with a minimum 120 ms voiced run. Exclude leading and trailing non-speech.
    spans=[];start=None
    for i,p in enumerate(values):
        if start is None and p>=.50:start=i
        elif start is not None and p<.35:
            if (i-start)*FRAME>=.12:spans.append((start,i))
            start=None
    if start is not None and (len(values)-start)*FRAME>=.12:spans.append((start,len(values)))
    return [(round(a[1]*FRAME,4),round(b[0]*FRAME,4)) for a,b in zip(spans,spans[1:]) if (b[0]-a[1])*FRAME>=.25]
def extend(row,probabilities):
    if not row.get('overview'):return
    spans=intervals(probabilities)
    maximum=float(row['audio']['seconds'])
    gaps=[];choices=[]
    for i,(l,r) in enumerate(spans):
        if not 0<l<r<maximum:raise ValueError('outside_voice_window')
        gaps.append(dict(id='speech-break-%04d'%(i+1),range_seconds=[l,r],seconds=round(r-l,4),
            replay_seconds=[round(max(0.,l-.42),4),round(min(maximum,r+.42),4)],transition=None))
    for j,e in enumerate(row['transitions']):
        e['speech_break_range_seconds']=None
        e['speech_break_seconds']=None
        lo,hi=e['replay_seconds']
        anchor=e.get('quiet_range_seconds') or [lo,hi]
        mid=sum(anchor)/2
        for i,(l,r) in enumerate(spans):
            if l>hi:break
            if r<lo:continue
            if (min(r,hi)-max(l,lo))/(r-l)<.8:continue
            dist=max(l-mid,mid-r,0)
            if dist<=.22:choices.append((dist,abs(.5*(l+r)-mid),j,i))
    seen=set()
    for _,_,j,i in sorted(choices):
        if j in seen or gaps[i]['transition'] is not None:continue
        e=row['transitions'][j];g=gaps[i];g['transition']=j;seen.add(j)
        e.update(speech_break_range_seconds=g['range_seconds'],speech_break_seconds=g['seconds'])
    row['speech_breaks']=gaps
    row['speech_break_method']=dict(kind='silero_vad_32ms',minimum_s=.25,minimum_speech_s=.12,on=.50,off=.35)
    row['overview']['speech_breaks']=dict(count=len(gaps),seconds=round(sum(v['seconds'] for v in gaps),4),
        linked=len(seen),unassigned=len(gaps)-len(seen))

