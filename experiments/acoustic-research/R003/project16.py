"""Fast evaluation of frozen adapters only. This file does not read human grades or ASR."""
from data9 import *
from context11 import ContextHead
from rubric16 import Rubric
def model_for(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    cls=ContextHead if state.get('kind')=='context11' else PairHead
    if state.get('kind')=='rubric16':cls=Rubric
    m=cls(**state['config'])
    m.load_state_dict(state['weights'])
    return m.to(DEVICE).eval()
def run(part,models):
    assert part in ('test','learn','arc')
    d=load(part)
    for family in models:
        root=BASE/family
        dest=root/(part+'.npz')
        paths=[root/f'fold{k}.pt' for k in range(5)]
        sources=[sha(p) for p in paths]
        if dest.is_file():
            with np.load(dest) as z:assert np.array_equal(z['sources'],sources)
            print('current',dest,flush=True);continue
        t0=time.perf_counter()
        results=[]
        for path in paths:
            model=model_for(path)
            results.append(evaluate(model,d,np.arange(len(d['ids']))))
        avg={k:np.mean([u[k] for u in results],0,dtype=float) for k in results[0]}
        safe_write(dest,ids=d['ids'],**avg,sources=sources)
        print(part,family,len(d['ids']),round(time.perf_counter()-t0,1),sha(dest),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
