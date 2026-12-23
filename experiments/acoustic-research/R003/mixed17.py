"""Same frozen phones, different masks and batch sizes, using the actual R003.9 nets."""
from pathlib import Path
import sys,json,numpy as np
from run_release import OUT,hexdigest,deployment
def extra_pad(inputs,n):
    import torch
    if not n:return inputs
    out=list(inputs)
    for k in (0,1,2,3,5,6):
        x=inputs[k]
        out[k]=torch.cat((x,x.new_zeros((len(x),n,*x.shape[2:]))),dim=1)
    return tuple(out)
def restore(order,values,n):
    if sorted(order)!=list(range(n)) or len(values)!=n or not np.isfinite(values).all():raise ValueError('sample count or number changed')
    y=np.empty(n,float)
    y[order]=values
    return y
def check(device):
    folder=OUT/'runtime9'
    assert deployment(folder)=='2210b0ca9bb533bd8782f5710c0da05fd8703ab52fea3a2d1776c7e5f0b2efbf'
    sys.path.insert(0,str(folder))
    from score import PairHead,verify,policy,A,torch,YS,Y0,grade9,adjust
    import data9
    sys.addaudithook(policy)
    verify()
    torch.set_num_threads(2)
    assert hexdigest(OUT/'stability_set.json')=='2d0cb87d8cc8e606d698ba3207111144410a18a9d708b79966e23794cfc73f9f'
    assert hexdigest(OUT/'selected9.npz')=='8a1268539328e21e2b10429e3e96f5107813b0e27af5f0f4598cd06e986f6038'
    cfg=json.loads((A/'calibration.json').read_text('utf8'))
    data9.DEVICE='cpu'
    data=data9.load('test')
    ids={k:i for i,k in enumerate(data['ids'])}
    ix=np.array([ids[k['id']] for k in json.loads((OUT/'stability_set.json').read_text('utf8'))])
    assert len(set(ix))==48
    with np.load(OUT/'selected9.npz') as book:
        assert np.array_equal(data['ids'],book['ids'])
        cov=book['completion'];cap=book['cap'];expected=book['p'][ix]
    nets=[]
    for k in cfg['params']:
        for j in range(5):
            part=torch.load(A/'heads'/f'{k}_{j}.pt',map_location='cpu',weights_only=True)
            assert part['fold']==j
            net=PairHead(**part['config'])
            net.load_state_dict(part['weights'])
            nets.append(net.eval().to(device))
    @torch.inference_mode()
    def compute(t,extra):
        sample=tuple(x.to(device) for x in extra_pad(data9.batch(data,t)[0],extra))
        with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'):
            preds=[net(*sample)[:5] for net in nets]
        a,w,p,o,u=[torch.stack(z) for z in zip(*preds)]
        grades=(a.cpu().numpy()*YS+Y0).clip(0,100).mean(0,dtype=float)
        val=dict(pred=grades,ordinal=o.sigmoid().cpu().numpy().mean(0,dtype=float),
              aux=u.sigmoid().cpu().numpy().mean(0,dtype=float),nw=data['nw'][t])
        return adjust(grade9(val,cov[t],cfg['calibration']),cov[t],cap[t])
    rng=np.random.default_rng(240617)
    report={'deployment':deployment(folder),'source':'Real cached speech, only final neural layers','device':device,'runs':{}}
    for size,pad in [(1,0),(2,5),(7,0),(16,13),(32,0),(48,27)]:
        order=rng.permutation(len(ix))
        p=np.concatenate([compute(ix[order[i:i+size]],pad) for i in range(0,len(ix),size)])
        result=restore(order,p,len(ix))
        if size==1:ref=result
        diff=np.abs(ref-result)
        info=dict(n=len(ix),extra=pad,median=float(np.median(diff)),max=float(diff.max()),pass_threshold=bool(max(diff)<=.1),
            cache_difference=float(max(abs(expected-result))))
        print(device,size,info,flush=True)
        report['runs'][str(size)]=info
    report['pass_all']=all(r['pass_threshold'] for r in report['runs'].values())
    (OUT/f'runtime9_mixed_{device}.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':check(sys.argv[1])
