"""Same-prompt / same-person audio, separated by corpus. Source tiers direct the L2 crop, never scores."""
from repeat_real import analyze,manifest
from run_release import *
from collections import Counter
from pathlib import Path
D=OUT/'external/l2arctic/paired-phrases'
def pairs(group):
    if group=='actors':
        for r,path in manifest():yield r,path,r['text']
    elif group=='learners':
        book=D/'excerpts.json'
        assert hexdigest(book)=='6bed261faf87736b068c8d5c8d736be2efbd86bcab59314e2cb48e96b2cea27c'
        counts=Counter()
        for z in json.loads(book.read_text('utf8')):
            pair=z['speaker'],z['group']
            counts[pair]+=1
            path=D/z['speaker']/(z['prompt']+'.wav')
            info=dict(key=z['id'],actor=z['speaker'],statement=z['group'],rep=counts[pair],start=z.get('start'),end=z.get('end'),skip=z.get('skip'),source_hash=z.get('wav_sha'))
            if not info['skip']:assert info['source_hash']==hexdigest(path)
            yield info,path,z['target']
        assert len(counts)==72 and set(counts.values())=={2}
def evaluate(recordings):
    info=dict(reasons=Counter(str(z['reason']) for z in recordings),**analyze(recordings))
    if isinstance(recordings[0]['actor'],str):
        info['by_phrase']={p:analyze([z for z in recordings if z['statement']==p]) for p in sorted(set(z['statement'] for z in recordings))}
        info['interpretation']='Same words in different carrier sentences. Corpus boundaries are automatic. No human overall scores.'
    else:info['interpretation']='Repeated same full sentence, neutral read speech, different takes, no human overall scores.'
    return info
def real(main,folder,name,device):
    g=OUT/f'{folder.name}_{name}_{device}.jsonl'
    stamp=deployment(folder)
    old=[json.loads(r) for r in g.read_text('utf8').splitlines()] if g.exists() else []
    assert all(z['deployment']==stamp for z in old)
    seen=set(z['key'] for z in old)
    with g.open('a',encoding='utf8') as f:
        for i,(row,path,text) in enumerate(pairs(name),1):
            if row['key'] in seen:continue
            start=time.perf_counter()
            if row.get('skip'):
                a=dict(state='source_missing',reason=row['skip'],research_score=None,official_score=None)
            else:
                a=main.score(path,text,row.get('start'),row.get('end'))
                assert a['official_score'] is None
            obj=dict(**row,**a,deployment=stamp,elapsed=time.perf_counter()-start)
            old.append(obj)
            print(json.dumps(obj,allow_nan=False),file=f,flush=True)
            if i%48==0:print(name,i,flush=True)
    assert len(old)==len(set(z['key'] for z in old))=={'actors':96,'learners':144}[name]
    data=evaluate(old)
    print(name,{k:v for k,v in data.items() if k in ['all_pairs','valid_pairs','absolute_median','absolute_p95','signed_mean','pass_study_targets','reasons']},flush=True)
    g.with_suffix('.json').write_text(json.dumps(data,indent=2,allow_nan=False),'utf8')
def main():
    folder=OUT/sys.argv[1]
    device=sys.argv[2]
    sys.path.insert(0,str(folder))
    from coach import Coach
    from score import policy,VERSION
    sys.addaudithook(policy)
    model=Coach(device)
    print(VERSION,device,flush=True)
    for name in sys.argv[3:] or ['actors','learners']:real(model,folder,name,device)
if __name__=='__main__':main()
