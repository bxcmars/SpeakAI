from corpus import *
from network import energy
from align import analyze
def build(part):
    items=[r for r in load_rows() if (r['part']=='test')==(part=='test')]
    ids=[];vals=[];start=time.perf_counter()
    for j,r in enumerate(items):
        path=OUT/'ctc'/(r['id']+'.npy')
        if not path.is_file():raise ValueError(path)
        signal=read(DATA/r['wav'])
        target=analyze(np.load(path),r['reference'])
        x=np.r_[energy(signal,r['reference']),target]
        ids.append(r['id']);vals.append(x)
        if j%500==499:print(part,j+1,round(time.perf_counter()-start,1),flush=True)
    np.savez(OUT/('phone_'+part+'.npz'),ids=ids,x=vals)
if __name__=='__main__':
    import sys
    build(sys.argv[1])
