"""Production-entry replay with actual files. No cached features, no access to target labels inside scoring."""
import time,sys,os,json,hashlib,argparse
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
start=time.perf_counter()
from score import Scorer,policy,torch,VERSION
from corpus import DATA,LOCAL,load_rows
import numpy as np
def inputs(group):
    if group=='test':
        for r in load_rows():
            if r['part']=='test':yield r['id'],DATA/r['wav'],r['reference']
    if group=='l2':
        d=DATA/'public/l2-arctic-holdout'
        for r in json.loads((d/'manifest.json').read_text('utf8'))['cases']:
            yield r['id'],d/'pcm16'/r['id']/'reading.wav',(d/r['text_path']).read_text('utf-8-sig').strip()
    if group in ['control','local']:
        d=LOCAL/'reports/pronunciada'/('robustness-input-v2' if group=='control' else 'independent-input')
        for r in json.loads((d/('manifest.json' if group=='control' else 'cases.json')).read_text('utf8'))['recordings']:
            yield r['id'],d/r['wav'],r['reference']
    if group=='smoke':
        for r in [z for z in load_rows() if z['part']=='test'][::100]:
            yield r['id'],DATA/r['wav'],r['reference']
def run(group,device,model,label):
    log=OUT/f'wave_{group}_{device}{label}.jsonl'
    seen=set()
    if log.exists():
        seen=set(json.loads(z)['id'] for z in log.read_text('utf8').splitlines())
    t=time.perf_counter()
    with log.open('a',encoding='utf8') as f:
        for j,(k,wav,text) in enumerate(inputs(group),1):
            if k in seen:continue
            if not wav.is_file():raise FileNotFoundError(wav)
            st=time.perf_counter()
            row=model.score(wav,text)
            duration=time.perf_counter()-st
            assert row['official_score'] is None
            f.write(json.dumps(dict(id=k,runtime=duration,**row),allow_nan=False)+'\n');f.flush()
            if j%250==0:print(group,j,round(time.perf_counter()-t,1),flush=True)
    a=[json.loads(z) for z in log.read_text('utf8').splitlines()]
    from collections import Counter
    rt=np.array([z['runtime'] for z in a if z['research_score'] is not None])
    print(group,len(a),Counter(z['reason'] for z in a),np.percentile(rt,[50,95,100]).round(4) if rt.size else None,'peak MiB',round(torch.cuda.max_memory_allocated()/2**20,1) if device=='cuda' else 0,flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+')
    p.add_argument('--device',default='cuda')
    p.add_argument('--label',default='')
    args=p.parse_args()
    model=Scorer(args.device)
    print('ready',round(time.perf_counter()-start,3),VERSION,args.device,flush=True)
    for g in args.groups:run(g,args.device,model,args.label)

