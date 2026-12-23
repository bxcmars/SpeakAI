"""Exercise actual offline CLI from a different working directory. Repeated full files, varied queue order."""
from run_release import *
import subprocess
LOCK='2d0cb87d8cc8e606d698ba3207111144410a18a9d708b79966e23794cfc73f9f'
def items():
    p=OUT/'stability_set.json'
    if hexdigest(p)!=LOCK:raise ValueError('Expected original stability set')
    rows=json.loads(p.read_text('utf8'))
    for r in rows:
        path=OUT.parents[1]/'data/pronunciation'/r['wav']
        if hexdigest(path)!=r['sha256']:raise ValueError('Expected original audio')
        yield dict(wav=os.path.relpath(path,OUT),text=r['text'],id=r['id'])
def run(pack,device,passes):
    folder=OUT/pack
    manifest=deployment(folder)
    sample=list(items())
    rng=np.random.default_rng(21993)
    rows=[]
    for j in range(passes):
        seq=np.arange(len(sample)) if not j else rng.permutation(len(sample))
        for i in seq:rows.append(dict(sample[i],id=str(j)+'_'+sample[i]['id']))
    batch=OUT/f'stable_batch_{passes}.jsonl'
    payload=''.join(json.dumps(r)+'\n' for r in rows).encode('utf8')
    if batch.exists():assert batch.read_bytes()==payload
    else:batch.write_bytes(payload)
    dest=OUT/f'stable_{pack}_{device}_{passes}.jsonl'
    if dest.exists():raise FileExistsError(dest)
    temp=dest.with_suffix('.partial')
    tic=time.perf_counter()
    with temp.open('wb') as f:
        cmd=[sys.executable,'-B',str(folder/'coach.py'),'--batch',str(batch),'--device',device]
        proc=subprocess.run(cmd,cwd=OUT,stdout=f,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    proc.check_returncode()
    results=[json.loads(z) for z in temp.read_text('utf8').splitlines()]
    assert [r['id'] for r in results]==[r['id'] for r in rows]
    assert all(r['official_score'] is None and r['device']==device for r in results)
    assert deployment(folder)==manifest
    temp.replace(dest)
    meta=dict(queue=hexdigest(batch),deployment=manifest,sha256=hexdigest(dest),n=len(results),seconds=time.perf_counter()-tic,valid=sum(r['research_score'] is not None for r in results))
    dest.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2),'utf8')
    print(pack,device,meta,flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
