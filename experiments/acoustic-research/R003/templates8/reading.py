"""Reference checking only. No score computation here. Indices start at zero, times are seconds."""
from __future__ import annotations
import re,math
def split(t):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", t.lower().replace("’","'"))
def alignment(ref,observed):
    n=len(ref);m=len(observed)
    a=[list(range(m+1))]
    for i,w in enumerate(ref,1):
        row=[i]
        for j,x in enumerate(observed,1):
            row.append(min(a[i-1][j-1]+int(x!=w),a[i-1][j]+1,row[-1]+1))
        a.append(row)
    items=[];i=n;j=m
    while i+j:
        if i and j and a[i][j]==a[i-1][j-1]+int(ref[i-1]!=observed[j-1]):
            i-=1;j-=1;items.append(('match' if ref[i]==observed[j] else 'substitution',i,j))
        elif i and a[i][j]==a[i-1][j]+1:
            i-=1;items.append(('omission',i,None))
        else:
            j-=1
            repeat=(j>0 and observed[j]==observed[j-1]) or (j+1<m and observed[j]==observed[j+1])
            items.append(('repeat' if repeat else 'addition',None,j))
    return items[::-1]
def interval(w,duration):
    s,e=w.get('start'),w.get('end')
    return type(s) in [int,float] and type(e) in [int,float] and 0<=s<e<=duration+.001
def compare(text,words,duration):
    ref=split(text)
    spoken=[z['text'].lower() for z in words]
    if not ref or not math.isfinite(duration) or duration<=0:return {'block':'invalid_reference_or_time','issues':[]}
    if not spoken:return {'block':'no_spoken_words','issues':[]}
    ops=alignment(ref,spoken)
    issues=[]
    for pos,(kind,i,j) in enumerate(ops):
        if kind=='match':continue
        indices=[]
        if j is None:
            for run in (ops[:pos][::-1],ops[pos+1:]):
                nearest=next((v for _,_,v in run if v is not None and interval(words[v],duration)),None)
                if nearest is not None:indices.append(nearest)
        else:
            indices.append(j)
            if kind=='repeat':
                indices.extend(k for k in (j-1,j+1) if 0<=k<len(spoken) and spoken[k]==spoken[j])
        windows=[words[k] for k in indices if interval(words[k],duration)]
        clip=None
        if windows:
            clip=[max(0.,round(min(z['start'] for z in windows)-.12,3)),
                  min(round(duration,3),round(max(z['end'] for z in windows)+.25,3))]
        issues.append(dict(kind='possible_'+kind,reference_index=i,recognized_index=j,reference=ref[i] if i is not None else None,
            heard=spoken[j] if j is not None else None,replay_seconds=clip))
    hits=sum(kind=='match' for kind,_,_ in ops)
    missing=sum(kind=='omission' for kind,_,_ in ops)
    n=len(ref)
    # Material content absence can block; a single suspected misread never subtracts points here.
    block=None
    if missing>=2 and missing*3>=n:block='possible_incomplete_reading'
    elif hits==0 and len(issues)>=3:block='reading_needs_reference_check'
    return {'block':block,'issues':issues}

