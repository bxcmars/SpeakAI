"""Existing phone errors and acoustic review. Count each source word exactly once; never fabricate article ratings."""
from measure34 import D,OUT,paired,normalize,total,sha,Counter,json,np
from scope41 import scope,ensure
from passage_records import word_window
from praatio import textgrid
from collections import defaultdict
from pathlib import Path
A=D/'scope41'
SRC=OUT/'external/l2arctic'
PLAN='5b47c0169dc4f0f98cf7b685b2bc9b2495d7ea89111f0995c80cc7bbbaa7d535'
def load(p):return json.loads(Path(p).read_text('utf-8-sig'))
def priority(p):
    return (-p['crosscheck'],-p['missing_peaks'],-p['missing_fraction'],p['i'])
def review(row):
    checked=scope(row)
    found={}
    phones=row['phonetic_coverage']['words']
    for g in row['segments']:
        for w in g['word_evidence']:
            k=w['index'];t=word_window(row,k)
            ensure(t is not None and t[1]>t[0],'no_word_window')
            q=phones[k];n=q['expected'];miss=n-q['support'] if n else -1
            found[k]=dict(i=k,review=w['suggest_replay'],window=t,missing_peaks=miss,
                missing_fraction=miss/n if n else -1.,crosscheck=int(w.get('acoustic_evidence',{}).get('independent_phone_check',False)))
    ensure(len(found)==checked['acoustic'],'word_coverage_mismatch')
    return found
def annotations(ex,m,ix):
    p=SRC/'corpus'/ex['speaker']/(ex['prompt']+'.TextGrid')
    ensure(sha(p)==ex['annotation_sha'] and sha(p.with_suffix('.wav'))==ex['wav_sha'],'different_annotation_source')
    grid=textgrid.openTextgrid(str(p),includeEmptyIntervals=False)
    ws=grid.getTier('words').entries;ph=grid.getTier('phones').entries
    labels=defaultdict(list)
    for t in ph:
        seq=[q.strip().upper() for q in t.label.split(',')]
        status='C' if len(seq)==1 else seq[-1]
        if seq[0] in ('SIL','SP','SPN','<SIL>') and status=='C':continue
        ensure(status in ('C','S','D','A'),'unexpected_label')
        ix['phone_'+status]+=1
        j=[k for k,w in enumerate(ws) if w.start<=(t.start+t.end)/2<w.end]
        if len(j)!=1:
            ix['out_of_word_'+status]+=1;continue
        labels[j[0]].append((status,(t.start+t.end)/2+m))
    return ws,labels
def align_one(e,r,src,ct):
    ensure(e['sha']==r['wave_sha256']==sha(D/e['audio']),'different_assembly')
    ensure(r['document']['text_sha256']==__import__('hashlib').sha256(e['text'].encode('utf8')).hexdigest(),'text_mismatch')
    pieces=review(r);allwords=[]
    for u in e['utterances']:
        i=u['index'];entry=src[u['source']];offset=u['seconds'][0]
        ensure(entry['speaker']==e['speaker'] and entry['group']==e['group'],'speaker')
        ws,labs=annotations(entry,offset,ct)
        sentence=r['document']['sentences'][i]
        lo,hi=sentence['first'],sentence['stop']
        ref=[normalize(z['text']) for z in r['document']['words'][lo:hi]]
        tg=[normalize(z.label) for z in ws];ct['tg_words']+=len(tg);ct['reference']+=len(ref)
        for a,b in paired(ref,tg,set()):
            if a is None or b is None or ref[a]!=tg[b]:
                ct['nonidentical']+=1;continue
            k=a+lo;w=ws[b]
            w0,w1=e['aligned_words'][i]['words'][b][1:]
            ensure(abs(offset+w.start-w0)<.001 and abs(offset+w.end-w1)<.001,'word_clock')
            ann=labs[b]
            truth=[(tag,t) for tag,t in ann if tag in ('C','D','S')]
            if not truth:ct['no_eligible_phones']+=1;continue
            errs=[t for tag,t in truth if tag!='C']
            link=r['content']['links'][k]
            cand=pieces.get(k,dict(i=k,review=False,window=None,missing_peaks=-1,missing_fraction=-1,crosscheck=0))
            win=cand['window']
            allwords.append(dict(source=u['source'],position=b,speaker=e['speaker'],word=ref[a],method=link['mode'],
                eligible=True,annotated=len(truth),sd=len(errs),sub=sum(z[0]=='S' for z in truth),
                deletion=sum(z[0]=='D' for z in truth),addition=sum(z[0]=='A' for z in ann),
                captured=sum(win[0]<=t<=win[1] for t in errs) if win else 0,**cand))
    original=[p['i'] for p in pieces.values() if p['review']]
    target=sorted([p for p in pieces.values() if p['review']],key=priority)
    for v in allwords:
        v['original']=v['i'] in original[:5];v['ordered']=v['i'] in [p['i'] for p in target[:5]]
    ct['all_review']+=len(original);ct['opportunities']+=len(original[:5])
    return allwords
def stats(a,mode):
    v=[x for x in a if mode(x)]
    hits=sum(x['sd']>0 for x in v);multi=sum(x['sd']>=2 for x in v)
    return dict(words=len(v),marked=hits,multiple=multi,frequency=hits/len(v) if v else None,
        recall=hits/sum(x['sd']>0 for x in a),substitution=sum(x['sub']>0 for x in v),deletion=sum(x['deletion']>0 for x in v),
        error_peaks_in_clip=total(sum(x['captured'] for x in v),sum(x['sd'] for x in v)))
def analyze(group,index,src):
    items=[e for e in index if e['kind']=='intact' and e['group']==group]
    ensure(len(items)==len(set(e['speaker'] for e in items))==12,'speaker_count')
    out=[];ct=Counter();by_sp={}
    protocol=load(D/'protocol40.json')
    for e in items:
        p=(D/'final40' if group=='holdout' else A/'development')/(e['key']+'.json')
        r=load(p);ensure(r['code']==protocol['config']['versions'],'wrong_engine')
        words=align_one(e,r,src,ct)
        by_sp[e['speaker']]=[sum(z['sd']>0 and z[k] for z in words) for k in ('original','ordered')]+[sum(z['original'] for z in words),sum(z['ordered'] for z in words)]
        out.extend(words)
    ensure(len(out)==len({(z['source'],z['position']) for z in out}),'duplicated_words')
    conditions=dict(all=lambda x:True,measured=lambda x:x['window'] is not None,review=lambda x:x['review'],
                   alternative=lambda x:x['method']=='substituted',omission=lambda x:x['method']=='omitted',
                   original=lambda x:x['original'],ordered=lambda x:x['ordered'])
    scores={k:stats(out,v) for k,v in conditions.items()}
    a=np.array(list(by_sp.values()),float)
    boot=a[np.random.default_rng(20261221).integers(0,len(a),(10000,len(a)))].sum(1)
    diff=boot[:,1]/boot[:,3]-boot[:,0]/boot[:,2]
    change=scores['ordered']['frequency']-scores['original']['frequency']
    res=dict(speakers=len(items),counts=dict(ct),scores=scores,change=change,paired_resampling_95=np.percentile(diff,[2.5,97.5]).tolist(),
              by_speaker=by_sp,eligible=len(out),review_count_matches=bool(scores['review']['words']==ct['all_review']),
              fixed_comparison=bool(scores['ordered']['words']==scores['original']['words']==ct['opportunities']))
    print(group,len(out),dict(ct))
    print([(k,x['words'],x['marked'],x['multiple']) for k,x in scores.items()],round(change,4),res['paired_resampling_95'])
    return res,out
def run():
    plan=next(OUT.glob('整篇回听复核方案-*.md'))
    ensure(sha(plan)==PLAN and sha(SRC/'corpus.json')=='89f0fd6822229bd08b66d860208edbc815558eb316e4a2d42da4115cf92dd7a1','protocol_changed')
    ensure(sha(D/'edited.json')==load(D/'protocol40.json')['config']['datasets']['edited'],'assembly_changed')
    src={r['id']:r for r in load(SRC/'corpus.json')};index=load(D/'edited.json')
    results={};sets={}
    for group in ('train','holdout'):
        results[group],sets[group]=analyze(group,index,src)
    ensure(not set(results['train']['by_speaker'])&set(results['holdout']['by_speaker']),'speaker_reuse')
    keep=all(v['fixed_comparison'] and v['change']>0 and v['scores']['ordered']['multiple']>=v['scores']['original']['multiple']
                for v in results.values()) and results['holdout']['change']>=.1-1e-12
    results.update(apply_order=bool(keep),plan_sha256=PLAN,whole_score=None,independent=False)
    print('new_order_eligible',keep)
    for p,obj in [('word_review.json',results),('word_observations.json',sets)]:
        (A/p).write_text(json.dumps(obj,indent=1,allow_nan=False),'utf8')
if __name__=='__main__':run()
