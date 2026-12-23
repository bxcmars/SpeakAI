"""Project held-out clips through new heads, independent of labels, ASR or demographics."""
from extra30 import ExtraHead,extend
from train20 import q,SpeakerFree,BASE,sys,torch,np,sha,time,ToGPU
def model(path,family):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if family in ('e16','e16b'):cls=ExtraHead
    elif family=='e10':cls=SpeakerFree
    elif family in ('e1','e2','e11'):cls=q.PairHead
    else:raise ValueError(family)
    m=cls(**saved['config']).add_branch();m.load_state_dict(saved['weights'])
    return ToGPU(m.eval().to('cuda')).eval()
def run(part,models):
    assert part in ('test','learn','fresh')
    q.DEVICE='cpu'
    torch.cuda.set_per_process_memory_fraction(.21)
    original=q.load(part)
    for family in models:
        d=extend(original,family=='e16b') if family in ('e16','e16b') else original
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
            outputs.append(q.evaluate(m,d,np.arange(len(d['ids']))))
        vals={k:np.mean([u[k] for u in outputs],0,dtype=float) for k in outputs[0]}
        q.safe_write(dest,ids=d['ids'],**vals,sources=sources)
        print(part,family,len(d['ids']),round(time.perf_counter()-t0,1),sha(dest),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
