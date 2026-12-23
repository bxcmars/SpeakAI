"""Suggest a replay when a whole sentence has no lexical anchor but independent phone evidence.
Never sets a grade, ASR alignment, speech location, or word eligibility. Preserve the original status."""
def candidate(row,s):
    stream=row.get('phonetic_coverage',{})
    if stream.get('status')!='measured':return None
    lo=s['first'];hi=s['stop']
    words=stream['words'][lo:hi]
    if len(words)<2 or any(not w['expected'] for w in words):return None
    support=sum(w['support'] for w in words);target=sum(w['expected'] for w in words)
    if support<5 or support*2<target or not words[0]['support'] or not words[-1]['support']:return None
    indices=[t['observed'] for t in row['content']['links'][lo:hi] if t['observed'] is not None]
    if len(indices)<2:return None
    heard=row['observed'];left=heard[indices[0]]['start'];right=heard[indices[-1]]['end']
    first=words[0]['range_seconds'][0];last=words[-1]['range_seconds'][1]
    if last-first<.25 or first<left-.35 or last>right+.35 or left>first+.35 or first>left+.65 or last<right-.75:return None
    if min(last,right)-max(first,left)<.5*(last-first):return None
    clip=[round(max(0.,min(first,left)-.2),4),round(min(row['audio']['seconds'],max(right,last)+.2),4)]
    return dict(review_only_seconds=clip,ordered_phone_peaks=support,expected_phones=target,review_basis='timed_phone_context_no_lexical_match')
def attach(row):
    indices=[]
    for s in row.get('sentences',[]):
        if (s['reason']!='no_reliable_anchor' or s.get('source_range_seconds') is not None or
                s['acoustic_words'] or s.get('research_score') is not None):continue
        suggestion=candidate(row,s)
        if suggestion:
            s.update(suggestion)
            indices.append(s['index'])
    return indices
