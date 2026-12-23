"""Protect a long silent word boundary from a forced end-phone borrowing the next onset."""
import numpy as np
def adjust(heard,logits,t,lexicon,blank):
    changes=[];peaks=None
    for i,(p,q) in enumerate(zip(heard,heard[1:])):
        last=p.get('last_peak_s');next_onset=q.get('first_peak_s');first=p.get('first_peak_s')
        if first is None or last is None or next_onset is None:continue
        if last-first<.32 or not 0<=next_onset-last<=.045 or q.get('last_peak_s',0)<last:continue
        a=lexicon.get(p['text'].upper(),[]);b=lexicon.get(q['text'].upper(),[])
        if len(a)<2 or not b or a[-1]==b[0] or p.get('ctc_support',0)>=len(a):continue
        ix=round((last-.0125)*50)
        if not 1<=ix<len(logits) or int(logits[ix].argmax())!=b[0]:continue
        if peaks is None:peaks=logits.argmax(1)
        if peaks[ix-1]==b[0]:continue
        left=max(0,round((first-.0125)*50))
        keep=np.flatnonzero(peaks[left:ix]!=blank)
        if not len(keep):continue
        anchor=round((left+int(keep[-1]))*.02+.0125,4)
        if anchor<first or last-anchor<.25:continue
        silence=t.quiet(anchor,last,.25)
        if len(silence)!=1:continue
        l,r=silence[0]
        if l-anchor>.35 or last-r>.12:continue
        note=dict(previous=i,following=i+1,old_previous_end=last,old_next_start=next_onset,
            last_active_phone=anchor,next_active_phone=last,quiet_range_seconds=[round(float(l),4),round(float(r),4)])
        p['last_peak_s']=anchor
        q['first_peak_s']=last
        p['boundary_adjustment']=note
        changes.append(note)
    return changes
