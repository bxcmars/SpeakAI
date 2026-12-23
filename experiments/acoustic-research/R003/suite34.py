"""Article evidence runner. Validation never supplies expected events, or source timing, to the engine."""
from lab34 import *
import argparse,re
def items(group,source):
    for part in ('edited','natural') if source=='both' else [source]:
        rows=json.loads((D/(part+'.json')).read_text('utf8'))
        for r in rows:
            if group!='all' and r['group']!=group:continue
            yield part,r
def suite(folder,mode,group,source,device='cuda',limit=0,kinds=None):
    assert re.fullmatch('[a-zA-Z0-9_-]+',folder)
    path=D/folder;path.mkdir(exist_ok=True)
    setup=dict(source=source,mode=mode,device=device,group=group,versions=signature(),
          runtime9=deployment(HERE/'runtime9'),
          datasets={k:digest(D/(k+'.json')) for k in ('natural','edited') if source in ('both',k)},kinds=kinds)
    assert setup['runtime9']=='2210b0ca9bb533bd8782f5710c0da05fd8703ab52fea3a2d1776c7e5f0b2efbf'
    config=path/'config.json'
    if config.exists():assert json.loads(config.read_text('utf8'))==setup,'use a new run directory'
    else:atomic(config,setup)
    cases=[(k,r) for k,r in items(group,source) if not kinds or r['kind'] in kinds]
    if limit:cases=cases[:limit]
    tick=time.perf_counter()
    engine=Reader(device,locate_only=mode=='timing')
    engine.measure_timing=True
    print('starting',folder,len(cases),mode,'load',rd(time.perf_counter()-tick,2),flush=True)
    scoreable=Counter()
    for i,(corpus,ex) in enumerate(cases,1):
        src=D/ex['audio'];assert digest(src)==ex['sha']
        file=path/(ex['key']+'.json')
        if file.exists():r=json.loads(file.read_text('utf8'))
        else:
            r=engine.read(src,ex['text'])
            validate(r)
            assert r['code']==setup['versions'] and r['wave_sha256']==ex['sha']
            atomic(file,r)
        assert r['wave_sha256']==ex['sha'] and r['document']['text_sha256']==parse(ex['text'])['text_sha256']
        z=r.get('overview',{})
        scoreable[r['state']]+=1
        if i<=3 or i%8==0 or i==len(cases) or not z:
            print(i,ex['key'],z.get('located_sentences'),z.get('acoustic_words'),z.get('events',r['reason']),
                rd(time.perf_counter()-tick,1),flush=True)
    print('done',folder,len(cases),dict(scoreable),rd(time.perf_counter()-tick,1),
          'peak MiB',round(torch.cuda.max_memory_allocated()/2**20) if device=='cuda' else 0,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('mode',choices=['timing','full'])
    parser.add_argument('group',choices=['train','holdout','all'])
    parser.add_argument('source',choices=['edited','natural','both'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--kinds',nargs='*')
    suite(**vars(parser.parse_args()))
