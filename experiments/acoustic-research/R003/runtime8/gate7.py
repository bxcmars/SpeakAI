from math import isfinite
def veto(alert,q,cuts):
    if not isfinite(q) or not (0.<=q<=1.):return True
    code={None:0,'reading_needs_reference_check':1,'possible_incomplete_reading':2}.get(alert,3)
    return bool(q<cuts[code])
def decode_gate(alert,q,cuts):
    return dict(asr_alert=alert,block=(alert or 'review_reading_against_reference') if veto(alert,q,cuts) else None)
