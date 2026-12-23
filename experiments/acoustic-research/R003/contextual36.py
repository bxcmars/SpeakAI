"""Conservative reference alignment of clitics. The original ASR record stays inspectable."""
from collections import defaultdict
from article_text34 import normalize,align,spoken_forms

SUBJECTS={'it','he','she','that','there','where','what','who','how'}
D_SUBJECTS={'i','he','she','it','we','they','you'}
def proposals(doc,heard):
    candidates=defaultdict(list)
    words=doc['words'];text=[normalize(w['text']) for w in words]
    forms=set(text)
    # Only a same-sentence subject and finite auxiliary are eligible.
    for i,(a,b) in enumerate(zip(text,text[1:])):
        if words[i]['sentence']!=words[i+1]['sentence']:continue
        if a in SUBJECTS and b in ('is','has'):short=a+"'s"
        elif a in D_SUBJECTS and b in ('had','would'):short=a+"'d"
        else:continue
        if short in forms:continue
        s=doc['sentences'][words[i]['sentence']]
        left=tuple(text[i-2:i]) if i-s['first']>=2 else ()
        right=tuple(text[i+2:i+4]) if s['stop']-i>=4 else ()
        candidates[short].append((i,a,b,left,right))
    raw=[normalize(w['text']) for w in heard];out=[];edits=[]
    for j,w in enumerate(heard):
        def matches():
            for i,a,b,left,right in candidates.get(raw[j],()):
                if ((left and j>=2 and left==tuple(raw[j-2:j])) or
                    (right and right==tuple(raw[j+1:j+3]))):yield i,a,b
        options=list(matches())
        if len(options)!=1 or w.get('interpolated') or w['end']-w['start']<.04:
            out.append(w);continue
        middle=round(.5*(w['start']+w['end']),4)
        if j+1<len(raw) and middle>=heard[j+1]['start']:
            out.append(w);continue
        i,a,b=options[0]
        edits.append(dict(first=len(out),raw_first=j,original=[w['text']],aligned=[a,b],
            range_seconds=[w['start'],w['end']],candidate_reference=i,
            method='unique_context',evidence='one_contracted_form_not_two_independent_word_detections'))
        for token,lo,hi in [(a,w['start'],middle),(b,middle,w['end'])]:
            out.append(dict(text=token,start=lo,end=hi,window=w.get('window',0),
               timing='interpolated_spoken_form',interpolated=True,contraction_source=j))
    return out,edits

def attach(row,duration):
    d=row['document'];raw=row.get('raw_asr_words',row['observed'])
    stage,changes=proposals(d,raw)
    if not changes:return False
    hearing,old=spoken_forms(d,stage)
    aligned=align(d,hearing,duration)
    if not aligned['supported']:return False
    new=[]
    for p in changes:
        j=p['raw_first'];i=p['candidate_reference']
        v=[k for k,w in enumerate(hearing) if w.get('contraction_source')==j]
        if len(v)!=2 or v[1]!=v[0]+1:return False
        if any(u['mode']!='matched' or u['observed']!=k for u,k in zip(aligned['links'][i:i+2],v)):return False
        new.append({**p,'first':v[0]})
    for e in old:
        gap=sum(1 for p in changes if p['first']<e['raw_first'])
        new.append({**e,'raw_first':e['raw_first']-gap})
    row.update(raw_asr_words=raw,spoken_forms=sorted(new,key=lambda e:e['first']),observed=hearing,content=aligned)
    return True
