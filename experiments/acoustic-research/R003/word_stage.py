from frames import *
import sys
from phone_margin import word_margins
from occupancy_fit import original
def extract(part):
    t=time.perf_counter()
    a=original(part)
    keys=a['ids']
    out=[]
    f=OUT/f'critical_{part}.npz'
    offset=0
    for i,(k,n) in enumerate(zip(keys,a['lengths']),1):
        w=a['x'][offset:offset+n]
        with np.load(OUT/'neutral'/(k+'.npz')) as z,np.load(OUT/'zip'/(k+'.npz')) as gp:
            v=word_margins(z['logits'],gp['p0'],z['tar'],z['wi'],w)
        assert len(v)==n and np.isfinite(v).all()
        out.append(v)
        offset+=n
        if i%500==0:print(part,i,round(time.perf_counter()-t,2),flush=True)
    np.savez(f,x=np.concatenate(out),ids=keys,n=a['lengths'])
    print(part,np.concatenate(out).shape,sha(f),flush=True)
if __name__=='__main__':
    for q in sys.argv[1:]:extract(q)
