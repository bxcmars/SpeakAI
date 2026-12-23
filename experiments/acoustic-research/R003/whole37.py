"""Predefined whole-recording descriptors for expert supervision. No labels, scores or inferred targets."""
import numpy as np

def percentile(values,q):
    v=[float(x) for x in values if x is not None]
    if not v:return None
    if not np.isfinite(v).all():raise ValueError('nonfinite_feature')
    return round(float(np.percentile(v,q)),7)
def support_notes(r):
    ph=r.get('phonetic_coverage',{})
    if ph.get('status')!='measured':return []
    cues=[]
    for e in r.get('content',{}).get('events',[]):
        if e['kind'] not in ('possible_sentence_skip','possible_paragraph_skip'):continue
        indices=set(e['reference_indices'])
        cover=[s['index'] for s in r['document']['sentences'] if s['first'] in indices and s['stop']-1 in indices]
        if not cover:continue
        units=[ph['sentences'][i] for i in cover]
        n=sum(z['expected'] for z in units);hits=sum(z['support'] for z in units)
        if all(z['sparse'] for z in units):cue='phones_sparse'
        elif any(z['expected']>=6 and z['support']>=.5*z['expected'] for z in units):cue='conflicting_phones'
        else:cue='unresolved'
        cues.append(dict(id=e['id'],cue=cue,sentences=cover,observed_ordered_hits=hits,expected_phones=n))
    return cues

def features(row):
    o=row.get('overview')
    if not o:return None
    f=[s['research_score'] for s in row['segments'] if s['research_score'] is not None]
    t=[s for s in row['transitions'] if s['kind']!='skip_context']
    pace=o['pace'];pr=o['prosody']
    time=pace['active_span_seconds']-pace['internal_pause_seconds']
    v=pace['ctc_vowel_peaks']
    rates=[]
    for s in row['sentences']:
        z=s.get('pace')
        if not z:continue
        dur=z['active_span_seconds']-z['internal_pause_seconds']
        if dur>=.35 and z['ctc_vowel_peaks']>0:rates.append(z['ctc_vowel_peaks']/dur)
    c=row.get('phonetic_coverage',{})
    measured=c.get('status')=='measured' and c.get('expected',0)>0
    known=len(c.get('words',[]))-c.get('unknown_words',0)
    pauses=[s['quiet_seconds'] for s in t]
    resets=[abs(s['pitch_reset_st']) for s in t if s.get('pitch_reset_st') is not None]
    endings=[abs(s['prosody']['ending_change_st']) for s in row['sentences'] if s.get('prosody',{}).get('ending_change_st') is not None]
    values=dict(
        local_p10=percentile(f,10),local_p50=percentile(f,50),local_p90=percentile(f,90),
        ctc_supported_share=c['matched']/c['expected'] if measured else None,
        ctc_unpaired_peak_share=1.-c['matched']/c['observed'] if measured and c['observed'] else None,
        longest_gap_share=c['longest_unsupported_words']/known if measured and known else None,
        vowel_events_per_active_s=v/time if time>=.3 and v else None,
        within_sentence_rate_iqr=percentile(rates,75)-percentile(rates,25) if len(rates)>=2 else None,
        pause_share=pace.get('pause_share'),vowel_npvi=pace.get('inter_vowel_npvi'),
        transition_p50_s=percentile(pauses,50),transition_p90_s=percentile(pauses,90),
        pitch_span_st=pr.get('span_st'),pitch_reset_abs_p50_st=percentile(resets,50),
        terminal_abs_p50_st=percentile(endings,50))
    if not all(np.isfinite(x) for x in values.values() if x is not None):raise ValueError('nonfinite_feature')
    return values
def supplement(row):
    row['independent_skip_cues']=support_notes(row)
    row['article_features']=features(row)
    row['article_supervision']='unvalidated_no_expert_whole_ratings'
    return row
