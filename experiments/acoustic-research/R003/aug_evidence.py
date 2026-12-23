"""Acoustic word risk inputs from fixed nuisance pairs. Separate job to avoid rerunning large SSL models."""
from paired_features import training_cases,policy
from stack import Neutral,Zipa,word_data,torch,ref
from frames import *
from phone_margin import word_margins
import sys
def run(device):
    d=OUT/'paired_evidence'
    d.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    hub=Neutral(device);zipa=Zipa()
    tic=time.perf_counter()
    for i,(k,text,x) in enumerate(training_cases('voice'),1):
        p=d/(k+'.npy')
        if p.is_file():continue
        tar,wi,unresolved=ref(text)
        q,_=hub(x)
        w=word_data(q,text)
        z=zipa(x)[0]
        a=word_margins(q,z,tar,wi,w)
        assert np.isfinite(a).all()
        temp=p.with_suffix('.tmp.npy')
        np.save(temp,a)
        temp.replace(p)
        if i==1 or i%100==0:print(device,i,round(time.perf_counter()-tic,2),flush=True)
    print('complete',i,flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    run(sys.argv[1])
