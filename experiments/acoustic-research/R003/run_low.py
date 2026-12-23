"""Raw file through the full offline runtime. Check resume against code and both model inventories."""
import sys,os,time,hashlib,json,collections,argparse
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
def hexdigest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def deployment(folder):
    files=sorted(folder.glob('*.py'))+[folder/'assets/sha256.json',folder/'reference-asr/inventory.json']
    return hashlib.sha256(''.join(hexdigest(p) for p in files).encode()).hexdigest()
def full_rows(group):
    from corpus import load_rows,DATA,LOCAL
    if group=='low':
        for r in load_rows():
            if r['part']=='test' and r['y'][0]<40:yield r['id'],DATA/r['wav'],r['reference'],False
    elif group in ('control','local'):
        root=LOCAL/'reports/pronunciada'/('independent-input' if group=='local' else 'robustness-input-v2')
        for r in json.loads((root/('cases.json' if group=='local' else 'manifest.json')).read_text('utf8'))['recordings']:
            yield r['id'],root/r['wav'],r['reference'],True
    elif group=='arctic':
        d=OUT/'external/l2arctic'
        for r in json.loads((d/'corpus.json').read_text('utf8')):
            p=d/'corpus'/r['speaker']/(r['prompt']+'.wav')
            assert hexdigest(p)==r['wav_sha']
            yield r['speaker']+'_'+r['prompt'],p,r['text'],False
    elif group=='epa':
        from epa_probe import rows
        from epa_wav import normalized
        for r in rows():yield r['id'],normalized(r['wav']),r['text'],False
    else:raise ValueError(group)
def main(args):
    start=time.perf_counter()
    base=OUT/args.release
    sys.path.insert(0,str(base))
    from coach import Coach,VERSION
    from score import policy,torch,split_text,Scorer
    sys.addaudithook(policy)
    stamp=deployment(base)
    class Instrumented(Coach):
        def estimate(self,*args,**kwargs):
            a=super().estimate(*args,**kwargs)
            self.acoustic={'research_score':round(a[0],2),'reason':None}
            return a
    model=Instrumented(args.device)
    print(VERSION,args.device,'ready seconds',round(time.perf_counter()-start,2),stamp,flush=True)
    for group in args.groups:
        start=time.perf_counter()
        path=OUT/('release_'+args.release+'_'+group+'_'+args.device+'.jsonl')
        old=[json.loads(z) for z in path.read_text('utf8').splitlines()] if path.exists() else []
        assert all(z['model']==VERSION and z['deployment']==stamp for z in old)
        seen={x['id']:x for x in old}
        assert len(old)==len(seen)
        ok=list(full_rows(group))
        with path.open('a',encoding='utf8') as f:
            for j,(k,p,text,allow_parts) in enumerate(ok,1):
                wave_sha=hexdigest(p)
                if k in seen:
                    assert seen[k]['wave_sha256']==wave_sha
                    continue
                tic=time.perf_counter()
                model.acoustic={}
                if allow_parts and split_text(text):
                    r=model.sentences(p,text)
                    acoustic={}
                else:
                    r=model.score(p,text)
                    # The head may have been vetoed before numeric scoring, then ASR appends the same message.
                    if r['reason'] in ('review_reading_against_reference','coverage_requires_review') and ('word_evidence' not in r):
                        acoustic=r
                        assert r['research_score'] is None
                    elif r.get('content',{}).get('block') and r['reason']==r['content']['block']:
                        acoustic=model.acoustic
                        assert acoustic and acoustic['research_score'] is not None
                    elif r['reason']:acoustic=r
                    else:acoustic=model.acoustic
                elapsed=time.perf_counter()-tic
                assert r['official_score'] is None
                assert r['research_score'] is None or r['research_score']==acoustic['research_score']
                item=dict(id=k,deployment=stamp,wave_sha256=wave_sha,elapsed=elapsed,
                    acoustic_score=acoustic.get('research_score'),acoustic_reason=acoustic.get('reason'),**r)
                print(json.dumps(item,allow_nan=False),file=f,flush=True)
                old.append(item)
                if j in [1,5] or j%100==0:
                    print(group,j,round(time.perf_counter()-start,1),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
        assert len(old)==len(ok) and len(set(x['id'] for x in old))==len(old)
        print(group,len(old),collections.Counter(x['reason'] for x in old),np.percentile([x['elapsed'] for x in old],[50,95,100]),flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('release')
    cli.add_argument('groups',nargs='+')
    cli.add_argument('--device',default='cuda')
    main(cli.parse_args())
