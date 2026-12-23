"""Reference and content evidence only. Never converts transcript similarity to a grade."""
import re,math,hashlib
import numpy as np
from collections import Counter
TOKEN=re.compile(r"[A-Za-z0-9]+(?:[’'][A-Za-z0-9]+)*")
TITLE={'mr','dr','mrs','ms','prof','jr','sr','st','gen','rev','capt','sgt','hon','col','mt'}
SPELL={'colour':'color','colours':'colors','favourite':'favorite','travelling':'traveling','centre':'center',
       'neighbour':'neighbor','neighbours':'neighbors','organisation':'organization','recognise':'recognize',
       'realise':'realize','ok':'okay','grey':'gray','theatre':'theater','metres':'meters','kilometres':'kilometers'}
ONES='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
def normalize(t):
    t=t.lower().replace('’',"'")
    if t.isdigit() and len(t)<=2 and int(t)<len(ONES) and str(int(t))==t:return ONES[int(t)]
    return SPELL.get(t,t)
def parse(text):
    if not isinstance(text,str) or len(text)>120000:raise ValueError('reference_not_supported')
    tokens=list(TOKEN.finditer(text))
    if not tokens:raise ValueError('missing_english_reference')
    if len(tokens)>6000:raise ValueError('reference_too_long')
    ws=[];sent=[];pars=[];fresh=True;new_para=True
    for i,t in enumerate(tokens):
        if new_para:pars.append(dict(index=len(pars),first=i,stop=i))
        if fresh:sent.append(dict(index=len(sent),paragraph=len(pars)-1,first=i,stop=i,start_char=t.start()))
        after=text[t.end():tokens[i+1].start() if i+1<len(tokens) else len(text)]
        word=t[0].lower().replace('’',"'")
        ws.append(dict(index=i,spelling=t[0],text=word,start_char=t.start(),end_char=t.end(),paragraph=len(pars)-1,
                       sentence=len(sent)-1,separator_after=after.strip()))
        pars[-1]['stop']=i+1;sent[-1]['stop']=i+1
        sent[-1]['end_char']=t.end()+len(after.rstrip())
        # Blank lines and newlines after terminal punctuation mark paragraphs.
        new_para=bool(re.search(r'(?:\r\n|\n|\r)[ \t]*(?:\r\n|\n|\r)',after.replace('\r\n','\n')))
        punct=bool(re.search(r'[.?!…]',after))
        if after.strip()=='.' and i+1<len(tokens):
            following=tokens[i+1][0]
            if word in TITLE or (len(word)==1 and after=='.') or (word.isdigit() and following.isdigit() and after=='.'):
                punct=False
            if len(word)==1 and word!='i' and following[0].isupper() and t[0].isupper():punct=False
        new_para=new_para or (punct and ("\n" in after or "\r" in after))
        fresh=new_para or punct
    for row in sent:row['text']=text[row['start_char']:row['end_char']]
    return dict(words=ws,sentences=sent,paragraphs=pars,text_sha256=hashlib.sha256(text.encode('utf8')).hexdigest(),
                unsupported_numbers=[w['index'] for w in ws if any(c.isdigit() for c in w['text'])])
def paired(a,b,starts):
    """Global affine-gap alignment, linear cost arrays and a byte per backpointer.
    A lower opening cost at a sentence boundary preserves multi-sentence gaps."""
    n,m=len(a),len(b)
    if (n+1)*(m+1)>60000000:raise ValueError('alignment_too_large')
    ids={k:i for i,k in enumerate(set(a)|set(b))}
    code=np.array([ids[k] for k in b],dtype=np.int32)
    steps=np.arange(m+1,dtype=np.int32)*80
    best=steps+52;best[0]=0
    drop=np.full(m+1,10**8,np.int32)
    pointers=np.zeros((n+1,m+1),np.uint8)
    pointers[0,1:]=2;pointers[0,2:]|=8
    for i,t in enumerate(a,1):
        cont=drop+80
        new=best+(119 if i-1 in starts else 132)
        drop=np.minimum(cont,new)
        diag=np.empty_like(best);diag[0]=10**8
        diag[1:]=best[:-1]+(code!=ids[t])*117
        candidate=np.minimum(diag,drop)
        gap=np.empty_like(best);gap[0]=10**8
        gap[1:]=np.minimum.accumulate(candidate[:-1]-steps[:-1])+steps[1:]+52
        best=np.minimum(candidate,gap)
        ptr=np.where(gap<candidate,2,np.where(drop<diag,1,0)).astype(np.uint8)
        ptr|=((cont<new).astype(np.uint8)<<2)
        ptr[1:]|=((gap[:-1]+80<candidate[:-1]+132).astype(np.uint8)<<3)
        pointers[i]=ptr
    i,j=n,m;edits=[];state=int(pointers[i,j])&3
    while i or j:
        cur=int(pointers[i,j])
        if state==0:
            assert i and j
            i-=1;j-=1;edits.append((i,j))
        elif state==1:
            assert i
            i-=1;edits.append((i,None))
            if cur&4:continue
        else:
            assert j
            j-=1;edits.append((None,j))
            if cur&8:continue
        state=int(pointers[i,j])&3
    return edits[::-1]
def partition(doc,first,stop,gaps):
    """Tile once. No duplicate context words in estimates or uncovered 1–2 word tail."""
    if stop-first<=10:return [(first,stop)] if first<stop else []
    w=doc['words'];cost={first:0.};prev={}
    for j in range(first+3,stop+1):
        for i in range(max(first,j-10),j-2):
            if i not in cost:continue
            edge=0. if j==stop else 2.0
            if j<stop:
                edge-=1.82*bool(re.search(r'[,;:–—]',w[j-1]['separator_after']))
                edge-=min(1.9,3.8*max(0.,float(gaps.get(j,0.))))
            val=cost[i]+1.+.13*(j-i-7)**2+edge
            if val<cost.get(j,math.inf):cost[j]=val;prev[j]=i
    result=[];j=stop
    while j>first:result.append((prev[j],j));j=prev[j]
    return result[::-1]
def span(heard,a,b,duration,margin=.29):
    start=0. if a<0 else heard[min(a,len(heard)-1)]['start'] if heard else 0.
    end=duration if b>=len(heard) else heard[max(0,b)]['end'] if heard else duration
    return [round(max(0.,start-margin),4),round(min(duration,end+margin),4)]
def insert_kind(seq,b,start,end):
    k=end-start
    if seq==b[end:end+k] or (start>=k and seq==b[start-k:start]):return 'possible_repetition'
    if ('i mean' in ' '.join(seq) or any(s in seq for s in ('sorry','rather','oops')) or
        (k>=2 and end<len(b) and seq[0]==b[end] and seq[1:]!=b[end+1:end+k])):
        return 'possible_self_correction'
    return 'possible_addition'
def align(doc,heard,duration):
    if not math.isfinite(duration) or duration<=0:raise ValueError('invalid_duration')
    for j,t in enumerate(heard):
        if not 0<=t['start']<t['end']<=duration+.0002 or j and t['start']<heard[j-1]['start']:
            raise ValueError('bad_word_clock')
    words=doc['words'];a=[normalize(t['text']) for t in words];b=[normalize(t['text']) for t in heard]
    n=len(a);m=len(b)
    from article_restart34 import resolve
    starts={s['first'] for s in doc['sentences']}
    path,forced=resolve(a,b,paired(a,b,starts),starts,paired)
    events=[];links=[];inserted={};consecutive=longest=0
    def event(kind,idx,obs,anchor,win):
        key='issue-%04d'%(len(events)+1)
        events.append(dict(id=key,kind=kind,reference_indices=idx,observed_indices=obs,before_index=anchor,
            reference=[a[i] for i in idx],heard=[b[i] for i in obs],replay_seconds=win,
            source='transcript_and_timing',review='needs_review'))
        return key
    p=0;jnext=0
    while p<len(path):
        i,j=path[p]
        if i is None:
            f=p
            why=forced.get(j)
            while p<len(path) and path[p][0] is None and forced.get(path[p][1])==why:p+=1
            obs=[r for _,r in path[f:p]]
            start=obs[0];end=obs[-1]+1;jnext=end
            issued=why[3] if why else insert_kind(b[start:end],b,start,end)
            key=event(issued,[],obs,len(links),span(heard,start,end-1,duration))
            if why:
                events[-1]['retry_until']=why[2]-1
                events[-1]['replay_seconds']=span(heard,start,why[2]-1,duration)
            inserted[len(links)]=key;consecutive=0
            continue
        if j is None:
            f=p
            while p<len(path) and path[p][1] is None:p+=1
            end=path[p-1][0]+1
            while i<end:
                para=doc['paragraphs'][words[i]['paragraph']]
                sent=doc['sentences'][words[i]['sentence']]
                if i==para['first'] and para['stop']<=end and len(doc['paragraphs'])>1:
                    z=para['stop'];kind='possible_paragraph_skip'
                elif i==sent['first'] and sent['stop']<=end and len(doc['sentences'])>1:
                    z=sent['stop'];kind='possible_sentence_skip'
                else:z=min(sent['stop'],end);kind='possible_omission'
                # Omitted material has no observed centre. Include its audible neighbours.
                key=event(kind,list(range(i,z)),[],i,span(heard,jnext-1,jnext,duration))
                for r in range(i,z):links.append(dict(reference=r,observed=None,mode='omitted',event=key))
                i=z
            consecutive=0;continue
        mode='matched' if a[i]==b[j] else 'substituted'
        key=None
        if mode=='substituted':key=event('possible_substitution',[i],[j],i,span(heard,j,j,duration))
        consecutive=consecutive+1 if mode=='matched' else 0
        longest=max(longest,consecutive)
        links.append(dict(reference=i,observed=j,mode=mode,event=key));jnext=j+1;p+=1
    assert [t['reference'] for t in links]==list(range(n))
    c=Counter(t['mode'] for t in links)
    supported=bool(m and (longest>=3 or c['matched']>=min(n,3) and c['matched']/max(n,m)>=.35))
    counts=dict(reference=n,observed=m,matched=c['matched'],substituted=c['substituted'],omitted=c['omitted'],
        added=m-c['matched']-c['substituted'],longest_run=longest)
    return dict(links=links,events=events,insertions=inserted,counts=counts,supported=supported)
def spoken_forms(doc,heard):
    """Resolve unambiguous orthographic contractions for alignment. Keep original tokens and timing evidence."""
    table={"i'm":('i','am'),"let's":('let','us'),"can't":('can','not'),"won't":('will','not')}
    for pronoun in ('i','we','you','they','she','he','it'):
        table[pronoun+"'ll"]=(pronoun,'will')
        if pronoun in ('you','we','they'):table[pronoun+"'re"]=(pronoun,'are')
        if pronoun in ('i','you','we','they'):table[pronoun+"'ve"]=(pronoun,'have')
    for verb in ('do','does','did','is','are','was','were','has','have','had','must','would','could','should'):
        table[verb+"n't"]=(verb,'not')
    tokens=[w['text'] for w in doc['words']]
    forms=set(tokens)
    pairs={(p,q) for k,(p,q) in enumerate(zip(tokens,tokens[1:]))
           if doc['words'][k]['sentence']==doc['words'][k+1]['sentence']}
    expand={c:t for c,t in table.items() if c not in forms and t in pairs}
    join={t:c for c,t in table.items() if c in forms and t not in pairs}
    items=[];changes=[];j=0
    while j<len(heard):
        w=heard[j];label=w['text'].lower().replace('’',"'")
        p=(label,heard[j+1]['text'].lower()) if j+1<len(heard) else None
        if p in join and heard[j+1]['start']-w['end']<=.29:
            nxt=heard[j+1]
            combined={**w,'text':join[p],'end':max(nxt['end'],w['end']),'joined_form':True}
            if 'last_peak_s' in nxt:combined['last_peak_s']=nxt['last_peak_s']
            else:combined.pop('last_peak_s',None)
            for key in ('ctc_support','dictionary_phones'):
                if key in w and key in nxt:combined[key]=w[key]+nxt[key]
                else:combined.pop(key,None)
            changes.append(dict(first=len(items),raw_first=j,original=list(p),aligned=[join[p]],
                                range_seconds=[w['start'],combined['end']]))
            items.append(combined);j+=2
        elif label in expand and w['end']-w['start']>.016:
            parts=expand[label];mid=round(.5*(w['start']+w['end']),4)
            if j+1<len(heard) and mid>heard[j+1]['start']:
                items.append(w);j+=1;continue
            changes.append(dict(first=len(items),raw_first=j,original=[w['text']],aligned=list(parts),
                                range_seconds=[w['start'],w['end']]))
            for token,lo,hi in [(parts[0],w['start'],mid),(parts[1],mid,w['end'])]:
                items.append(dict(text=token,start=lo,end=hi,window=w.get('window',0),
                                  timing='interpolated_spoken_form',interpolated=True))
            j+=1
        else:items.append(w);j+=1
    return items,changes
