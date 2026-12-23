"""Matched training protocols across two alternative acoustic encoders. No ASR text or decoding."""
from grain_fit import *
def alternate_context(z,extra):
    hub=z[:,-2:,:].astype('float16')
    assert len(z)==len(extra) and hub.shape[-1]==768
    return np.concatenate([extra,np.pad(hub,((0,0),(0,0),(0,256)))],axis=1)
def augmented(data,key):
    root=OUT/('alt_bf_'+key)
    h=data['ctx'].cpu().numpy()
    rows=[]
    b=0
    for i,n in enumerate(data['lens']):
        alt=np.load(root/(data['ids'][i]+'.npy'))
        assert alt.shape==(n,5,1024)
        rows.append(alternate_context(h[b:b+n],alt))
        b+=n
    assert b==len(h)
    data['ctx']=torch.as_tensor(np.concatenate(rows),device=DEVICE)
    return data
def launch(key,src,ids):
    base=OUT/('alt_cv_'+key)
    base.mkdir(exist_ok=True)
    d=augmented(dataset(src,True),key)
    for j in ids:
        if src=='train':
            f=split(d['sp'])
            output={}
            for k in range(5):
                tr=np.where(f!=k)[0];te=np.where(f==k)[0]
                assert not set(d['sp'][tr])&set(d['sp'][te])
                p=base/f'g{j}_{k}.pt'
                if not (p.exists() and p.with_suffix('.val.npz').exists()):fit(d,tr,te,p,PLANS[j],k)
                with np.load(p.with_suffix('.val.npz')) as z:
                    assert np.array_equal(z['ix'],te)
                    for field in ['pred','word','ordinal','phones']:
                        if field not in output:output[field]=np.zeros((len(f),*z[field].shape[1:]),np.float32)
                        output[field][te]=z[field]
            np.savez(base/f'oof{j}.npz',**output,ids=d['ids'],fold=f)
            print('OOF',key,j,summary(scores(d['y'][:,0],output['pred'][:,0],d['sp'])),flush=True)
        elif src=='test':
            preds=[evaluate(load_model(base/f'g{j}_{k}.pt'),d,np.arange(len(d['ids']))) for k in range(5)]
            np.savez(base/f'test{j}.npz',**{field:np.array([p[field] for p in preds]).mean(0) for field in preds[0]},ids=d['ids'])
        else:raise ValueError(src)
if __name__=='__main__':launch(sys.argv[1],sys.argv[2],[int(z) for z in sys.argv[3:]] or range(4))
