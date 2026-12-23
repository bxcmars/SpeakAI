"""Capture HuBERT layer 10 with the original, frozen, per-recording frame alignment."""
from views22 import sources,Neutral,torch,policy
from frames import *
from stack import dp,log_softmax,window
import sys
B=OUT/'model9'
BASE_SHA='e7d96d8777cd5f6061851a38eab4f42526d14ffbb71b30419791e6dc6b7c4042'
def material28(part,ids):
    if part in ('learn','voice','fresh'):
        yield from sources(part,ids)
    elif part in ('train','test'):
        assert sha(MAN)=='9b2bdd1f459fe16ef8b9f1e594df6d5a727d038415abcdbe421c33f3bdeefe27'
        by={r['id']:r for r in json.loads(MAN.read_text('utf-8-sig'))['recordings'] if r['split']==({'train':'train','test':'holdout'}[part])}
        assert set(by)==set(ids)
        for k in ids:yield k,read(DATA/by[k]['wav'])
    else:raise ValueError(part)
@torch.inference_mode()
def encode(hub,x):
    x=(x-x.mean())/np.sqrt(x.var()+1.e-7)
    with torch.autocast('cuda',dtype=torch.float16):
        r=hub.model(torch.as_tensor(x[None,:],device='cuda'),output_hidden_states=True)
    v=r.hidden_states[10][0].half().cpu().numpy()
    h=r.hidden_states[12][0].half().cpu().numpy()
    q=r.logits[0].float().cpu().numpy()
    assert np.isfinite(v).all() and v.shape==h.shape==(len(q),768)
    return v,h,q
def run(part,hub,limit):
    folder=B/f'hidden28_{part}';folder.mkdir(exist_ok=True)
    z=np.load(B/f'{part}.npz')
    ids,n,tar,ct=[z[k] for k in ('ids','n','tar','ctx')]
    all_ix=[];count=[];diffs=[];sign=[];tic=time.perf_counter()
    for i,((k,x),a,r) in enumerate(zip(material28(part,ids),n.cumsum()-n,n,strict=True)):
        assert k==ids[i];dest=folder/f'{i}.npz'
        fp=hashlib.sha256(x.tobytes()).hexdigest()
        expected=tar[a:a+r]
        if not dest.exists():
            v,h,q=encode(hub,x)
            if part in ('train','test','voice'):
                root='paired_voice' if part=='voice' else 'neutral'
                with np.load(OUT/root/f'{k}.npz') as p:
                    assert np.array_equal(expected,p['tar'])
                    ix=p['ix']
            else:
                zz=dp(log_softmax(q,axis=-1),expected)
                ix=zz[1] if zz is not None else np.linspace(0,len(q)-1,r,dtype=int)
            assert len(ix)==r and ix.max()<len(v) and ix.min()>=0
            matches=window(h,ix).astype('float16')
            mismatch=np.max(np.abs(matches.astype(float)-ct[a:a+r,6,:768].astype(float)))
            if mismatch>.20:raise ValueError((part,k,mismatch))
            tmp=dest.with_suffix('.partial.npz')
            np.savez(tmp,v=v,ix=ix,id=k,hash=fp,delta=mismatch,base=BASE_SHA)
            tmp.replace(dest)
        with np.load(dest) as row:
            assert row['hash']==fp and row['id']==k and row['base']==BASE_SHA
            count.append(len(row['v']))
            diffs.append(float(row['delta']))
            all_ix.append(row['ix'])
            sign.append(sha(dest))
        if i==0 or (i+1)%400==0:print(part,i+1,round(time.perf_counter()-tic,1),'max difference',max(diffs),flush=True)
        if limit and i+1==limit:return
    assert len(ids)==len(count)
    dest=B/f'hidden28_{part}.npz'
    if not dest.exists():
        features=np.empty((sum(count),768),'float16')
        for i,a in enumerate(np.cumsum(count)-count):
            with np.load(folder/f'{i}.npz') as f:features[a:a+count[i]]=f['v']
        tmp=dest.with_suffix('.partial.npz')
        np.savez(tmp,seq=features,lens=count,ix=np.concatenate(all_ix),ids=ids,n=n,source=sign,base=BASE_SHA)
        tmp.replace(dest)
    with np.load(dest) as f:assert np.array_equal(f['source'],sign)
    print(part,len(ids),'frames',sum(count),'max',max(count),'max delta',max(diffs),'time',round(time.perf_counter()-tic,1),sha(dest),flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    torch.set_num_threads(2)
    hub=Neutral()
    for part in sys.argv[2:]:run(part,hub,int(sys.argv[1]))
