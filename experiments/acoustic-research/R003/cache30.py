from frames import *
from insert30 import per_word,encode_gaps
import sys
B=OUT/'model9'
def stream(part,ids):
    if part in ['train','test']:
        for k in ids:
            with np.load(OUT/'neutral'/(k+'.npz')) as z:yield k,z['logits'],(z['tar'],z['wi'])
    else:
        from views22 import sources,Neutral,torch,policy
        sys.addaudithook(policy)
        torch.set_num_threads(2)
        hub=Neutral()
        for k,w in sources(part,ids):
            q,_=hub(w)
            yield k,q,None
def build(part):
    p=B/f'{part}.npz'
    z=np.load(p)
    n,nw,tar,wi,ids=[z[k] for k in ('n','nw','tar','wi','ids')]
    dest=B/('insert30_'+part+'.npz')
    src=sha(OUT/'insert30.py');base=sha(p)
    if dest.exists():
        with np.load(dest) as v:assert v['source']==src and v['base']==base
        return
    tic=time.perf_counter();words=[];gaps=[]
    for j,((key,q,check),l,a) in enumerate(zip(stream(part,ids),n,n.cumsum()-n,strict=True)):
        assert ids[j]==key
        t=tar[a:a+l];i=wi[a:a+l]
        if check is not None:assert np.array_equal(t,check[0]) and np.array_equal(i,check[1])
        f=encode_gaps(q,t)
        gaps.append(f);words.append(per_word(f,i))
        if (j+1)%500==0:print(part,j+1,round(time.perf_counter()-tic,1),flush=True)
    w=np.concatenate(words);g=np.concatenate(gaps)
    assert len(w)==sum(nw) and len(g)==len(tar)+len(n)
    temp=dest.with_suffix('.tmp.npz')
    np.savez(temp,word=w,gaps=g,n=n,nw=nw,ids=ids,base=base,source=src)
    temp.replace(dest)
    print(part,len(g),len(w),int(g[:,11].sum()),round(time.perf_counter()-tic,1),sha(dest),flush=True)
if __name__=='__main__':
    for part in sys.argv[1:]:build(part)
