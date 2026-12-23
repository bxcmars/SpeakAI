"""One-time small feature extension for the frozen learner set. Never read its scores."""
from real_checks import pairs
from frames import *
from optional9 import optional_evidence
import sys
sys.path.insert(0,str(OUT/'runtime8'))
from score import policy,Neutral,Zipa,load_file,controlled_gain,torch
def run():
    torch.set_num_threads(1)
    base=OUT/'model9'
    z=np.load(base/'learn.npz')
    pos=z['n'].cumsum()-z['n']
    j=0;out=[]
    hub=Neutral('cuda');zipa=Zipa()
    tar=z['tar'];wi=z['wi'];n=z['n']
    for r,path,text in pairs('learners'):
        if r['skip']:continue
        assert r['key']==z['ids'][j]
        x,bad=load_file(path,r['start'],r['end']);assert not bad
        x,_=controlled_gain(x)
        sl=slice(pos[j],pos[j]+n[j])
        out.append(optional_evidence(hub(x)[0],zipa(x)[0],tar[sl],wi[sl]))
        j+=1
    assert np.array_equal(z['nw'],[len(u) for u in out])
    np.savez(base/'optional_learn.npz',ids=z['ids'],x=np.concatenate(out),n=z['nw'])
    print('learner extension',j,flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    run()
