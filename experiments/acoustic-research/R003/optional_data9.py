from corpus import *
from optional9 import optional_evidence
from occupancy_inputs import insert,ref
from collections import defaultdict
from pack9 import BASE
import sys
def prepare(part):
    target=BASE/f'optional_{part}.npz'
    if target.is_file():print('stored',sha(target));return
    train=part=='train'
    rows=[r for r in load_rows() if (r['split']=='train')==train]
    by=defaultdict(list)
    for i,r in enumerate(rows):by[r['speaker']].append(i)
    ids=[];real=[];negative=[];known=[]
    tic=time.perf_counter()
    for i,r in enumerate(rows):
        k=r['id']
        with np.load(OUT/'neutral'/(k+'.npz')) as z,np.load(OUT/'zip'/(k+'.npz')) as u:
            q=z['logits'];zz=u['p0']
            ids.append(k);real.append(optional_evidence(q,zz,z['tar'],z['wi']))
        if train:
            for phase in (0,1):
                s,a=insert(i,rows,by,phase)
                tar,wi,miss=ref(s)
                assert not miss
                negative.append(optional_evidence(q,zz,tar,wi))
                known.extend(a)
        if (i+1)%250==0:print(part,i+1,round(time.perf_counter()-tic,1),flush=True)
    z=np.load(OUT/f'targets_{part}.npz')
    assert np.array_equal(ids,z['ids']) and np.array_equal([len(x) for x in real],z['nw'])
    data=dict(ids=ids,x=np.concatenate(real),n=z['nw'])
    if train:
        original=np.load(OUT/'occupancy_train.npz')
        assert np.array_equal([len(x) for x in negative],original['n'])
        assert np.array_equal(known,original['missing'])
        data.update(aug=np.concatenate(negative))
    np.savez(target,**data);print('complete',sha(target),flush=True)
if __name__=='__main__':
    for g in sys.argv[1:]:prepare(g)
