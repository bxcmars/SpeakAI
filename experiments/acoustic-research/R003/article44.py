"""Passage-only, non-official transfer of short expert evidence. References are never used as grades."""
from bridge44 import ensure,protected,aggregate
from scope41 import scope
from whole37 import support_notes
from gap44 import budget
from math import isfinite
VERSION='R003.44'
def union(ranges):
    out=[]
    for left,right in sorted(tuple(pair) for pair in ranges):
        ensure(isfinite(left) and isfinite(right) and 0<=left<=right,'time_bounds')
        if left==right:continue
        if not out or left>out[-1][1]:
            out.append((left,right))
        elif right>out[-1][1]:out[-1]=(out[-1][0],right)
    return out
def span(a):return sum(r-l for l,r in union(a))
def residual(speech,silence):
    # Keep each range at most once. Remove all independently measured speech breaks from retried speech.
    pieces=[]
    for start,end in union(speech):
        for a,b in union(silence):
            if b<=start:continue
            if a>=end:break
            if start<a:pieces.append((start,a))
            start=max(start,b)
            if start>=end:break
        if start<end:pieces.append((start,end))
    return pieces
def flow(r,cfg):
    voiced=r['audio']['detected_speech_seconds'];duration=r['audio']['seconds']
    ensure(0<voiced<=duration+.001,'bad_speech_span')
    breaks=[e['range_seconds'] for e in r.get('speech_breaks',[])]
    pauses=[];extra=[]
    for j,t in enumerate(r['transitions']):
        k=t['kind'];seconds=t.get('speech_break_seconds') or 0.;interval=t.get('speech_break_range_seconds')
        if k not in cfg['pause'] or not interval:continue
        typical=cfg['pause'][k]['p95_s']
        lo,hi=interval
        ensure(0<=lo<hi<=duration+.001 and abs((hi-lo)-seconds)<=.002,'broken_pause')
        if hi-lo<=typical+1.e-6:continue
        extra.append((lo+typical,hi))
        pauses.append(dict(id='transition-'+str(j+1),previous=t['previous']+1,following=t['following']+1,
            range_s=interval,excess_s=round(hi-lo-typical,5),replay_seconds=t['replay_seconds'],kind=k))
    retries=[];groups=[]
    for event in r['content']['events']:
        if event['kind'] not in ('possible_repetition','possible_self_correction'):continue
        words=[r['observed'][i] for i in event['observed_indices']]
        good=[w for w in words if w.get('ctc_support',0)>0 and w.get('first_peak_s') is not None and w.get('last_peak_s') is not None
              and not w.get('interpolated',False)]
        z=dict(id=event['id'],kind=event['kind'],replay_seconds=event['replay_seconds'],supported=len(good),range_s=None)
        if good:
            lo=good[0]['first_peak_s'];hi=good[-1]['last_peak_s']
            if 0<=lo<hi<=duration+.001:
                groups.append((lo,hi));z['range_s']=[lo,hi]
        retries.append(z)
    retries_active=residual(groups,breaks+extra)
    retry_s=span(retries_active)
    excess_s=span(extra)
    ok=retry_s<voiced
    factor=(voiced-retry_s)/(voiced+excess_s) if ok else None
    return dict(factor=factor,voiced_s=voiced,retried_s=round(retry_s,5),excess_s=round(excess_s,5),
         retry_ranges_s=[list(t) for t in retries_active],pauses=pauses,retries=retries,consistent=ok)
def sections(r,features,cfg,z,time_check=True):
    valid={str(g['index']) for g in r['segments'] if g['research_score'] is not None}
    ensure(valid==set(features),'missing_or_duplicate_projection')
    parts=[];covered=set();skipped=set();gaps=[]
    for g in r['segments']:
        if g['research_score'] is None:continue
        key=str(g['index']);q=features[key]
        ensure(abs(q['short']-g['research_score'])<=.010001 and len(q['word'])==g['stop']-g['first'],'local_projection_mismatch')
        s=set(range(g['first'],g['stop']))
        ensure(not covered&s,'overlap');covered.update(s)
        a=protected(q,cfg)
        a.update(index=g['index'],first=g['first'],stop=g['stop'],sentence=g['sentence']+1,paragraph=g['paragraph']+1,
                 source_range_seconds=g['source_range_seconds'],short_score=g['research_score'],localized_words=len(g['word_evidence']))
        parts.append(a)
    events={e['id']:e for e in r['content']['events']}
    cues=support_notes(r)
    ensure(cues==r.get('independent_skip_cues',[]),'mismatched_phone_cues')
    for cue in cues:
        words=set()
        for i in cue['sentences']:
            item=r['sentences'][i];words.update(range(item['first'],item['stop']))
        span_evidence=budget(r,cue['sentences']) if time_check and cue['cue']=='unresolved' else None
        timed=bool(span_evidence and span_evidence['supports_gap'])
        eligible=(cue['cue']=='phones_sparse' or timed) and not (words&covered)
        if eligible:
            ensure(not words&skipped,'duplicate_omission')
            skipped.update(words)
        gaps.append(dict(id=cue['id'],sentences=[i+1 for i in cue['sentences']],words=len(words),status=cue['cue'],
                    counted=eligible,temporal_support=span_evidence,source='acoustic_gap' if timed else cue['cue'],phones=cue['expected_phones'],hits=cue['observed_ordered_hits'],
                    replay_seconds=events[cue['id']]['replay_seconds']))
    all_words=set(range(z['reference']))
    ensure(covered|skipped<=all_words and len(covered)>=z['acoustic'],'invalid_coverage')
    unknown=all_words-covered-skipped
    return parts,gaps,dict(reference=z['reference'],localized=z['acoustic'],modeled=len(covered),
        internal_alignment_gaps=len(covered)-z['acoustic'],missing=len(skipped),unknown=len(unknown),unknown_indexes=sorted(unknown),
        supported_sentences=z['sentence_local'],total_sentences=z['sentence_count'],all_word_counts_retained=True)
def estimate(r,features,cfg,time_check=True):
    z=scope(r)
    ensure(r['acoustic_version']==cfg['short_model'] and cfg['version']==VERSION and cfg['whole_score_enabled'] is False,
          'wrong_version')
    result=dict(version=VERSION,short_model=cfg['short_model'],state='insufficient_evidence',official_score=None,
           whole_score=None,whole_score_enabled=False,experimental_estimate=None,estimate_scope='transfer_without_passage_labels',extended_gap_check=time_check,
           uncertainty='scenarios_are_not_confidence_intervals',switch_owner='user',warnings=z['warnings'].copy(),
           scope=None,time=None,dimensions=None,segments=[],omissions=[],evidence=r.get('article_features'),article_labels=0)
    if not r.get('overview'):return result
    parts,gaps,info=sections(r,features,cfg,z,time_check)
    timing=flow(r,cfg)
    result.update(time=timing,scope=info,segments=parts,omissions=gaps)
    if info['supported_sentences']<2 and 'single_sentence_only' not in result['warnings']:result['warnings'].append('need_two_supported_sentences')
    if info['unknown']>info['reference']/2:result['warnings'].append('unmeasured_majority')
    if not timing['consistent']:result['warnings'].append('inconsistent_timing')
    if not parts or info['supported_sentences']<2 or info['unknown']>info['reference']/2 or not timing['consistent']:return result
    if info['unknown']:result['warnings'].append('unresolved_coverage')
    if info['internal_alignment_gaps']:result['warnings'].append('internal_alignment_gaps')
    if any(g['source']=='acoustic_gap' for g in gaps):result['warnings'].append('time_supported_omission_review')
    if any(not g['counted'] for g in gaps):result['warnings'].append('check_omission_evidence')
    d=aggregate(parts,info['missing'],info['unknown'],timing['factor'])
    result.update(state='estimated_research_only',experimental_estimate=round(d['estimate'],2),dimensions=d)
    return result
