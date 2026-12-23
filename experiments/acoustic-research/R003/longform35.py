"""Long sequence engineering challenge. Several minutes from one existing development speaker, no grades."""
from corpus34 import *
from article_text34 import parse
from pathlib import Path
from frames import read
S=D/'long35'
def build():
    refs=json.loads((D/'edited.json').read_text('utf8'))
    x=next(r for r in refs if r['key']=='ABA_intact' and r['group']=='train')
    assert sha(D/x['audio'])==x['sha']
    raw=read(D/x['audio']);sents=parse(x['text'])['sentences']
    atoms=[]
    for s in x['utterances']:
        i=s['index'];a,b=[round(v*16000) for v in s['seconds']]
        atoms.append((sents[i]['text'],raw[a:b],s['source']))
    # The first two cycles intentionally contain identical full paragraphs.
    order=list(range(14))*2
    rng=np.random.default_rng(3511)
    for cycle in range(4):order+=list(map(int,rng.permutation(14)))
    cuts=[0,4,9,14,18,23,28,32,37,42,46,51,56,60,65,70,74,79,84]
    ref='\n\n'.join(' '.join(atoms[v][0] for v in order[a:b]) for a,b in zip(cuts,cuts[1:]))
    doc=parse(ref);assert len(doc['sentences'])==84 and len(doc['paragraphs'])==18
    S.mkdir(exist_ok=True)
    (S/'reference.txt').write_text(ref,encoding='utf8',newline='\n')
    samples={}
    for edited in (False,True):
        name='changed' if edited else 'intact'
        items=[];tic=0;expected=[];emitted=[]
        def emit(y):
            nonlocal tic
            old=tic;tic+=len(y);items.append(y);return [old/16000,tic/16000]
        def gap(t):return emit(np.zeros(round(t*16000),'float32'))
        drop=[];events=[]
        if edited:
            drop=list(range(cuts[7],cuts[8]))+[62]
            events=[dict(kind='possible_paragraph_skip',sentences=drop[:-1]),dict(kind='possible_sentence_skip',sentences=[62])]
        for j,i in enumerate(order):
            if j in drop:continue
            pad=.43 if j in cuts else .19
            if edited and j==73:
                events.append(dict(kind='long_pause',before=j,seconds=gap(2.65)))
            else:gap(pad)
            if edited and j==40:
                events.append(dict(kind='possible_repetition',before=j,seconds=emit(atoms[i][1])))
                gap(.21)
            emitted.append(dict(index=j,source=atoms[i][2],seconds=emit(atoms[i][1])))
        gap(.3)
        path=S/(name+'.wav');wave16(path,np.concatenate(items))
        samples[name]=dict(sha256=sha(path),seconds=tic/16000,drop=drop,expected=events,spoken=emitted)
        print(name,tic/16000,len(emitted),'sentences',len(doc['words']),'reference words')
    dump(S/'manifest.json',dict(grade=None,speaker='ABA',origin='edited_utterances_from_development_audio',reference_sha=sha(S/'reference.txt'),samples=samples))
def review(name,r):
    meta=json.loads((S/'manifest.json').read_text('utf8'))['samples'][name]
    assert r['wave_sha256']==meta['sha256']
    drop=meta['drop'];mis=[s['index'] for s in r['sentences'] if s['source_range_seconds'] is None]
    expected={s['index']:s['seconds'] for s in meta['spoken']}
    shifts=[];centers=[]
    for q in r['sentences']:
        if q['index'] not in expected:
            assert q['acoustic_words']==0
            continue
        a,b=expected[q['index']]
        if q['source_range_seconds'] is None:continue
        l,h=q['source_range_seconds']
        centers.append(bool(l<(a+b)/2<h))
        shifts.append(abs((a+b)/2-(l+h)/2))
    issues=r['content']['events']
    reps=[e for e in issues if e['kind']=='possible_repetition']
    found_issues=[(e['kind'],e['sentence']) for e in issues if e['kind'] in {'possible_paragraph_skip','possible_sentence_skip','possible_repetition','possible_self_correction'}]
    cue=None
    if drop:
        specs={e['kind']:e for e in meta['expected']}
        targets=specs['possible_repetition']['seconds']
        repeated=any(e['replay_seconds'][0]<sum(targets)/2<e['replay_seconds'][1] and e['sentence']==40 for e in reps)
        pause=next((q for q in r['transitions'] if q['following']==73),{})
        cue=dict(found_repeat=repeated,pause_seconds=pause.get('quiet_seconds'),inserted_pause=2.65,
                skip_ids_ok=all((e['kind'],e['sentences'][0]) in found_issues for e in meta['expected'][:2]))
    result=dict(seconds=meta['seconds'],omissions=mis,expected=drop,correct_positions=sum(centers),positions=len(expected),
          median_abs_center_error=float(np.median(shifts)) if shifts else None,worst_abs_center_error=max(shifts,default=None),
          cue=cue,alerts=found_issues,joins=len(r['joins']),anchored=sum(q['anchored'] for q in r['joins']),
          acoustic_words=r['overview']['acoustic_words'],elapsed=r['elapsed_seconds'],official_score=r['official_score'])
    print(name,result,flush=True)
    return result
def run():
    from lab34 import Reader,validate,torch
    text=(S/'reference.txt').read_text('utf8');model=Reader('cuda')
    results={}
    for s in ('intact','changed'):
        r=model.read(S/f'{s}.wav',text);validate(r)
        dump(S/f'{s}.json',r);results[s]=review(s,r)
    results['peak_MiB']=round(torch.cuda.max_memory_allocated()/2**20)
    dump(S/'review.json',results)
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='run':run()
    elif sys.argv[1]=='review':
        for s in ('intact','changed'):review(s,json.loads((S/f'{s}.json').read_text('utf8')))
