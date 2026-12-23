"""Article evidence. Each local acoustic score keeps its own scope and support flags."""
import time,numpy as np
from collections import Counter
from article_signal34 import crop,prosody,boundary,word_pace,rd,frac,win,RATE
from article_text34 import partition
from coach import inspect_text,decode_gate
from score import reference_check
def interval_tokens(links,i,j):
    return [r['observed'] for r in links[i:j] if r['observed'] is not None]
def edges(words,i,j):
    left=words[i].get('first_peak_s',words[i]['start'])
    right=words[j].get('last_peak_s',words[j]['end'])
    return rd(left),rd(max(left,right))
def number_summary(vals):
    if not vals:return dict(count=0,minimum=None,p10=None,median=None,p90=None)
    q=np.percentile(vals,[0,10,50,90])
    return dict(count=len(vals),minimum=rd(q[0],2),p10=rd(q[1],2),median=rd(q[2],2),p90=rd(q[3],2))
def segment(engine,doc,links,heard,t,x,a,b):
    words=doc['words']
    n=b-a
    idx=interval_tokens(links,a,b)
    target=' '.join(w['text'] for w in words[a:b])
    report=dict(first=a,stop=b,reference=target,sentence=words[a]['sentence'],paragraph=words[a]['paragraph'],
        observed_indices=idx,source_range_seconds=None,word_evidence=[],research_score=None,official_score=None,
        state='withheld',reason=None,scope='local_fragment')
    if not idx:return report|dict(reason='no_corresponding_speech')
    modes=Counter(l['mode'] for l in links[a:b])
    if modes['matched']<min(2,n):return report|dict(reason='insufficient_reference_anchors')
    if len(idx)*3<2*n:return report|dict(reason='fragment_incomplete')
    i,j=idx[0],idx[-1]+1
    lo,hi=crop(t,heard,i,j)
    report['source_range_seconds']=[lo,hi]
    if hi-lo<.5 or hi-lo>15:return report|dict(reason='fragment_duration')
    failure=reference_check(target)
    if failure:return report|dict(reason=failure)
    if engine.head is None:return report|dict(reason='timing_diagnostic')
    z=engine.head.score_signal(x[round(lo*RATE):round(hi*RATE)],target,lo)
    q=z.pop('_reference_support',0.)
    # A transcript may withhold an unreliable reference, but never changes the numeric output.
    local=dict(transcript=' '.join(w['text'] for w in heard[i:j]),words=[
        dict(text=w['text'],start=max(.0,w['start']-lo),end=min(hi-lo,w['end']-lo)) for w in heard[i:j]])
    warning=inspect_text(target,local,hi-lo)['block']
    block=decode_gate(warning,q,engine.head.match['cuts'])['block']
    val=z['research_score'] if not z['reason'] and not block else None
    report.update(reason=z['reason'] or block,state='local_research_only' if val is not None else 'withheld',
        research_score=val,audio=z.get('audio'),unmatched_reference_words=int(modes['omitted']),
        extra_spoken_words=j-i-len(idx),matched_word_count=int(modes['matched']))
    if val is not None:
        assert len(z['word_evidence'])==n and z['official_score'] is None
        for w in z['word_evidence']:
            k=a+w['index'];link=links[k]
            if link['mode']=='omitted':continue
            item={**w,'index':k,'observed_index':link['observed'],'content_mode':link['mode']}
            item['replay_seconds']=[rd(max(lo,w['replay_seconds'][0])),rd(min(hi,w['replay_seconds'][1]))]
            report['word_evidence'].append(item)
    return report
def extended_events(row,t,logits,lexicon,blank):
    from scipy.special import log_softmax
    heard=row['observed'];links=row['content']['links'];events=row['content']['events']
    for e in events:
        i=e['before_index'];obs=e['observed_indices'];kind=e['kind']
        tag=min(i,len(links)-1)
        e['sentence']=row['document']['words'][tag]['sentence']
        e['paragraph']=row['document']['words'][tag]['paragraph']
        if kind in ('possible_repetition','possible_self_correction'):
            l=obs[0];r=obs[-1]
            after=interval_tokens(links,i,min(len(links),i+len(obs)))
            before=interval_tokens(links,max(0,i-len(obs)),i)
            if 'retry_until' in e:r=e['retry_until']
            elif after and kind=='possible_self_correction':r=after[-1]
            elif after and [heard[j]['text'] for j in after]==e['heard']:r=after[-1]
            elif before and [heard[j]['text'] for j in before]==e['heard']:l=before[0]
            e['replay_seconds']=win(heard[l]['start'],heard[r]['end'],t.seconds,.27)
            e['context_observed_indices']=[l,r]
        elif kind in ('possible_omission','possible_substitution') and len(e['reference_indices'])==1:
            ph=lexicon.get(e['reference'][0].upper())
            if not ph:continue
            prev=next((l['observed'] for l in reversed(links[:i]) if l['observed'] is not None),None)
            nxt=next((l['observed'] for l in links[i+1:] if l['observed'] is not None),None)
            a=max(0.,e['replay_seconds'][0] if prev is None else edges(heard,prev,prev)[1]+.012)
            b=min(t.seconds,e['replay_seconds'][1] if nxt is None else edges(heard,nxt,nxt)[0]-.012)
            if b<=a+.015:continue
            start=max(0,int(np.ceil((a-.0125)/.02)))
            end=min(len(logits),int(np.floor((b-.0125)/.02))+1)
            if end<=start:continue
            p=log_softmax(logits[start:end],axis=-1)
            greedy=p.argmax(1);peaks=np.flatnonzero((greedy!=blank)&(greedy!=np.r_[-1,greedy[:-1]]))
            hits=greedy[peaks];k=len(ph)
            # Best ordered, exact phone overlap with the locally detected CTC sequence.
            table=[0]*(k+1)
            for sound in hits:
                a0=table.copy()
                for j in range(k):table[j+1]=max(table[j],a0[j+1],a0[j]+int(sound==ph[j]))
            e['phonetic_context']=dict(range_seconds=[rd(a),rd(b)],expected_phones=k,observed_peaks=len(peaks),
                ordered_matches=int(table[-1]),reference_may_be_present=bool(k>=2 and table[-1]>=.66*k),
                note='local_phone_cues_only')
            if e['phonetic_context']['reference_may_be_present']:e['review']='conflicting_evidence'
        if not e['reference_indices'] and i==len(links):i-=1
        e['sentence']=row['document']['words'][i]['sentence']
        e['paragraph']=row['document']['words'][i]['paragraph']
def details(engine,row,t,x,beats,logits,start,blank):
    doc=row['document'];content=row['content'];links=content['links'];heard=row['observed']
    extended_events(row,t,logits,engine.lexicon,blank)
    from stack import V
    from article_phonetic34 import check_repeats,acoustic_restarts
    content['events'].extend(acoustic_restarts(logits,t,heard,content,doc,V,blank))
    content['events'].extend(check_repeats(logits,t,heard,content,doc,engine.lexicon,V,blank))
    segments=row['segments'];sentences=row['sentences'];events=content['events']
    pauses=[]
    for a,b in t.quiet(heard[0]['start'],heard[-1]['end'],.25):
        pauses.append(dict(id='pause-%04d'%(len(pauses)+1),range_seconds=[rd(a),rd(b)],
            seconds=rd(b-a),position='inside_or_unassigned',replay_seconds=win(a,b,t.seconds,.42)))
    word_coverage=set();weak=set();last=None
    for s in doc['sentences']:
        a,b=s['first'],s['stop']
        idx=interval_tokens(links,a,b)
        matches=sum(link['mode']=='matched' for link in links[a:b])
        event_ids=[e['id'] for e in events if a<=e['before_index']<b or
            (b==len(links) and e['before_index']==b) or (e['reference_indices'] and a<=e['reference_indices'][-1]<b)]
        q=dict(index=s['index'],paragraph=s['paragraph'],first=a,stop=b,events=event_ids,
               matched=matches,unmatched=b-a-len(idx),segments=[],state='not_located',
               acoustic_words=0,official_score=None,research_score=None,source_range_seconds=None)
        sentences.append(q)
        if not idx:
            q['reason']='no_corresponding_speech'
            continue
        if matches==0:
            q['reason']='no_reliable_anchor'
            continue
        i,j=idx[0],idx[-1]
        # Include a leading restart and a trailing insertion for tempo only.
        for e in events:
            if e['before_index']==a and e['observed_indices']:i=min(i,e['observed_indices'][0])
            if b==len(links) and e['before_index']==b and e['observed_indices']:j=max(j,e['observed_indices'][-1])
        low,high=crop(t,heard,i,j+1)
        if high<=low:
            q['reason']='overlapping_timestamps';continue
        first,last_t=edges(heard,i,j)
        q.update(state='located',reason=None,source_range_seconds=[low,high],first_observed=i,last_observed=j,
                 replay_seconds=win(low,high,t.seconds,.1),
                 pace=word_pace(t,low,high,j-i+1,beats),prosody=prosody(t,low,high))
        if last is not None:
            old,p=last
            transition=boundary(t,p,first)
            skipped=list(range(old['index']+1,s['index']))
            kind='skip_context' if skipped else 'paragraph' if old['paragraph']!=s['paragraph'] else 'sentence'
            transition.update(kind=kind,previous=old['index'],following=s['index'],not_located=skipped)
            row['transitions'].append(transition)
            for pause in pauses:
                center=sum(pause['range_seconds'])/2
                if p<=center<=first:pause['position']=kind;pause['following_sentence']=s['index']
        last=q,last_t
        gaps={}
        for v in range(a+1,b):
            left=links[v-1]['observed'];right=links[v]['observed']
            if left is not None and right is not None:
                gaps[v]=boundary(t,edges(heard,left,left)[1],edges(heard,right,right)[0])['quiet_seconds']
        for lo,hi in partition(doc,a,b,gaps):
            frag=segment(engine,doc,links,heard,t,x,lo,hi)
            frag['index']=len(segments)
            q['segments'].append(frag['index']);segments.append(frag)
            for item in frag['word_evidence']:
                w=item['index'];assert w not in word_coverage
                word_coverage.add(w);q['acoustic_words']+=1
                if item['suggest_replay']:weak.add(w)
                links[w].update(segment=frag['index'],acoustic_replay=item['replay_seconds'])
        n=q['acoustic_words']
        q['state']='complete_local_evidence' if n==b-a else 'partial_local_evidence' if n else 'timing_only'
        if n==0:q['reason']='no_supported_fragment'
    # No local means are assigned as sentence, paragraph or article grades.
    for p in doc['paragraphs']:
        subset=[s for s in sentences if s['paragraph']==p['index']]
        p['acoustic_words']=sum(s['acoustic_words'] for s in subset)
        p['located_sentences']=sum(s['source_range_seconds'] is not None for s in subset)
        p['sentence_count']=len(subset)
        p['official_score']=None
    row['pauses']=pauses
    n=len(links)
    valid=[z for z in segments if z['research_score'] is not None]
    cues=[z['research_score'] for z in valid]
    changes=[z['quiet_seconds'] for z in row['transitions'] if z['kind']!='skip_context']
    overview=dict(reference_words=n,matched_words=content['counts']['matched'],unlocated_words=content['counts']['omitted'],
        acoustic_words=len(word_coverage),acoustic_coverage=frac(len(word_coverage),n),review_word_count=len(weak),
        located_sentences=sum(s['source_range_seconds'] is not None for s in sentences),
        expected_sentences=len(sentences),expected_paragraphs=len(doc['paragraphs']),
        unlocated_paragraphs=sum(p['located_sentences']==0 for p in doc['paragraphs']),
        valid_fragments=len(valid),fragments_attempted=len(segments),fragment_score_distribution=number_summary(cues),
        fragment_withheld=dict(Counter(z['reason'] for z in segments if z['research_score'] is None)),
        pace=word_pace(t,max(0,heard[0]['start']-.28),min(t.seconds,heard[-1]['end']+.28),len(heard),beats),
        prosody=prosody(t,0,t.seconds),sentence_wpm=number_summary([s['pace']['words_per_minute'] for s in sentences
            if s.get('pace',{}).get('words_per_minute') is not None]),cross_sentence_pauses=number_summary(changes),
        events=dict(Counter(e['kind'] for e in events)))
    row.update(state='research_evidence' if valid else 'timing_only',reason=row['whole_score_reason'],
        overview=overview,elapsed_seconds=rd(time.perf_counter()-start))
    return row
