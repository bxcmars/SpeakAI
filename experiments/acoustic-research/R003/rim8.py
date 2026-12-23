"""Prepare nuisance views only for the official training speakers. No labels are generated."""
import sys
from voice_controls import cohort,DIR
from corpus import *
sys.path.insert(0,str(OUT/'runtime5'))
from score import policy,controlled_gain
from stack import Neutral,Alternative,Zipa,zipseg,combine,alternate_context,torch,word_data
def training_cases(name):
    rows=cohort('augment')
    assert len(rows)==2500 and all(r['part']!='test' for r in rows)
    d=DIR/'augment'
    inv=json.loads((d/'inventory.json').read_text('utf8'))
    assert sha(d/'inventory.json')=='4a41e30ffba595bf9aedea0bd6c10c1ff229bd2628715272c36f8d647844de68'
    for r in rows:
        k=r['id']
        source=DATA/r['wav']
        p=d/(k+'.npz')
        assert inv[p.name]==sha(p)
        with np.load(p) as z:
            assert sha(source)==json.loads(str(z['info']))['sha256']
            x=z['variant']
        if name=='rim':
            x=read(source)
            # Vary retained silent context without removing confident phone peaks.
            with np.load(OUT/'neutral'/(k+'.npz')) as z:
                first,last=z['ix'][[0,-1]]*320+200
            rng=np.random.default_rng(int(hashlib.sha256(('rim'+k).encode()).hexdigest()[:12],16))
            a,b=rng.integers(880,3601,size=2)
            left=max(0,min(len(x)-12800,first-a))
            right=min(len(x),max(left+12800,last+b))
            x=x[left:right].copy()
        elif name!='voice':raise ValueError(name)
        yield k,r['reference'],controlled_gain(x)[0]
def extract(name,backbone,device):
    from phone_margin import word_margins
    assert name=='rim' and backbone=='large'
    root=OUT/('paired_'+name)
    root.mkdir(exist_ok=True)
    torch.set_num_threads(5)
    start=time.perf_counter()
    if backbone=='large':
        a=Alternative('large',device)
        hub=Neutral(device);zp=Zipa()
    else:
        from multi_audio import Multilingual
        a=Multilingual(backbone)
    for i,(k,text,x) in enumerate(training_cases(name),1):
        orig=root/(k+'.npz')
        dest=orig if backbone=='large' else root/(k+'_'+backbone+'.npy')
        if dest.is_file():continue
        xhash=hashlib.sha256(x.tobytes()).hexdigest()
        if backbone=='large':
            q,h=hub(x)
            z,al=combine(x,text,np.zeros((len(q),4,768),'float16'),q,h)
            assert not al['unresolved']
            with np.load(OUT/'neutral'/(k+'.npz')) as m:
                assert np.array_equal(z['tar'],m['tar']) and np.array_equal(z['wi'],m['wi'])
            extra=a(x,z['ix'])
            z['h']=alternate_context(z['h'],extra)
            zi=zp(x)
            z['zip']=zipseg({'p'+str(j):v for j,v in enumerate(zi)},z['ix']).astype('float16')
            z['w']=word_data(q,text)
            z['margins']=word_margins(q,zi[0],z['tar'],z['wi'],z['w'])
            z['samples']=len(x)
            assert all(np.isfinite(t).all() for t in z.values())
            tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,**z,xhash=xhash)
        else:
            with np.load(orig) as z:
                assert str(z['xhash'])==xhash
                extra=a(x,z['ix'])
            tmp=dest.with_suffix('.tmp.npy')
            np.save(tmp,extra)
        tmp.replace(dest)
        if i%200==0 or i in [1,10,2500]:
            print(name,backbone,i,round(time.perf_counter()-start,2),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('ok',name,backbone,i,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    extract(*sys.argv[1:])
