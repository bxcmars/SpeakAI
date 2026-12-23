"""Derived without change to any neural input from the locked runtime9 score_signal."""
from context18 import contextual_quality
from score import *
def crop_signal(self,signal,text,offset,parent_passed):
    row=self.result()
    if signal is None or signal.ndim!=1 or not 8000<=len(signal)<=240000 or not np.isfinite(signal).all():
        return row|dict(reason='invalid_audio_or_duration')
    row['source_range_seconds']=[round(offset,4),round(offset+len(signal)/16000,4)]
    signal,change=controlled_gain(signal)
    info,bad=quality(signal)
    bad=contextual_quality(bad,parent_passed)
    info['input_rms_dbfs']=round(info['rms_dbfs']-change,2)
    info['gain_db']=round(change,3)
    row['audio']=info
    bad=bad or reference_check(text)
    if bad:return row|dict(reason=bad)
    normalized=' '.join(words(text))
    frames=self.speech.frames(signal)
    voice=self.speech.describe(signal,frames)
    info['detected_speech_seconds']=round(float(voice[0]),3)
    if voice[5]>=.90 or voice[6]>=.30:return row|dict(reason='unreliable_speech_spectrum')
    if voice[0]<.24:return row|dict(reason='insufficient_speech')
    base=self.base(signal)
    normal=margin(self.orientation,base)
    flipped=margin(self.orientation,self.base(signal[::-1].copy()))
    if reverse_evidence(normal,flipped):return row|dict(reason='unusual_playback_direction')
    q,h=self.hub(signal)
    z,alignment=combine(signal,normalized,base,q,h)
    if not alignment['valid'] or alignment['unresolved']:return row|dict(reason='alignment_not_supported')
    word=word_data(q,normalized)
    consistency=run_export(self.match,one(z['cov'][8:],word)[None,:])[0]
    row['_reference_support']=float(consistency)
    if consistency<float(self.match['cuts'][0]):return row|dict(reason='review_reading_against_reference')
    zipall=self.zip(signal)
    zipx=zipseg({'p'+str(i):v for i,v in enumerate(zipall)},z['ix'])
    features=word_margins(q,zipall[0],z['tar'],z['wi'],word)
    z['margins']=features
    z['risk']=np.column_stack([forest(m,features) for m in self.risk])
    z['voice_cap']=sparse_guard(voice_evidence(signal,frames,z['tar']),self.config['speech_guard'])[0]
    info['activity_limit']=round(float(z['voice_cap']),3)
    if self.bert is not None:z['bert']=self.bert(signal,z['ix'])
    alt=self.large(signal,z['ix']) if self.large is not None else None
    score,cues,coverage=self.estimate(z,zipx,word,alt)
    if not np.isfinite(coverage) or not np.isfinite(cues).all():return row|dict(reason='numerical_failure')
    if coverage<70:return row|dict(reason='coverage_requires_review')
    if not np.isfinite(score):return row|dict(reason='numerical_failure')
    field=next(r for r in self.config['intervals'] if r[0]<=score<r[1])
    row['development_error_band_90']=[round(floor(score+field[i]),1) for i in [3,4]]
    row['word_evidence']=time_evidence(z,words(text),cues,self.config['review_cut'],len(signal)/16000,offset)
    for item in row['word_evidence']:
        if not item['suggest_replay']:continue
        j=item['index']
        ix=np.flatnonzero(z['wi']==j)
        item['acoustic_evidence']={'aligned_phones':len(ix),'first_phone_peak_s':item['first_peak_s'],
            'last_phone_peak_s':item['last_peak_s'],'cue':'local_acoustic_pattern_needs_review',
            'independent_phone_check':bool(z['risk'][j,1]>=.5)}
    row['duration_group']='shorter_than_0.8s' if len(signal)<12800 else 'standard'
    return row|dict(state='research_only',research_score=round(score,2))
