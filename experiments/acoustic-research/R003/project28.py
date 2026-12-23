"""Apply only trained acoustic heads, no label path or gate changes."""
from train28 import q,BASE,sys,torch,np,sha,time,ToGPU,Tuned,attach,evaluate28,BASE_SHA,OUT
def model(path,family):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    p=saved['plan']
    assert family=='e15' and p['source']==BASE_SHA and p['method']==sha(OUT/'lora28.py') and p['input']==sha(OUT/'data28.py')
    m=Tuned(**saved['config']).add_adapter()
    m.load_state_dict(saved['weights'])
    return ToGPU(m.eval().cuda()).eval()
def run(part,models):
    assert part in ('test','learn','fresh')
    q.DEVICE='cpu'
    torch.cuda.set_per_process_memory_fraction(.57)
    original=q.load(part)
    for family in models:
        d=attach(original)
        root=BASE/family
        dest=root/(part+'.npz')
        paths=[root/f'fold{k}.pt' for k in range(5)]
        sources=[sha(p) for p in paths]
        if dest.is_file():
            with np.load(dest) as z:assert np.array_equal(z['sources'],sources)
            print('current',dest,flush=True);continue
        t0=time.perf_counter()
        outputs=[]
        for path in paths:
            m=model(path,family)
            outputs.append(evaluate28(m,d,np.arange(len(d['ids']))))
        vals={k:np.mean([u[k] for u in outputs],0,dtype=float) for k in outputs[0]}
        q.safe_write(dest,ids=d['ids'],**vals,sources=sources)
        print(part,family,len(d['ids']),round(time.perf_counter()-t0,1),sha(dest),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
