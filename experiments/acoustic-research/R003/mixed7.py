"""Mixed-size evaluation of actual masked neural networks. Use existing real acoustic features only."""
import sys,os,time,json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
def check(pack,device):
    root=OUT/pack
    sys.path.insert(0,str(root))
    from score import policy,verify
    from stack import Grain,Ordered,A,torch,alternate_context,YS,Y0,single_prediction
    sys.addaudithook(policy)
    verify()
    torch.set_num_threads(2)
    cfg=json.loads((A/'calibration.json').read_text('utf8'))
    paths=json.loads((OUT/'stability_set.json').read_text('utf8'))
    keys=[r['id'] for r in paths]
    ids={k:i for i,k in enumerate(np.load(OUT/'targets_test.npz')['ids'])}
    pos=np.array([ids[k] for k in keys])
    with np.load(OUT/'nz_test.npz') as q:
        n=q['n']
        starts=np.cumsum(n)-n
        seq=q['seq']
        zipx=[seq[starts[i]:starts[i]+n[i]] for i in pos]
    del seq
    c=np.load(OUT/('selected'+cfg['version']+'.npz'))['completion'][pos]
    nw0=np.load(OUT/'targets_test.npz')['nw']
    word_start=np.cumsum(nw0)-nw0
    risk=np.column_stack([np.load(OUT/f'crit{u}_test.npz')['p'] for u in (4,6)])
    evidence=[risk[word_start[i]:word_start[i]+nw0[i]] for i in pos]
    factor=np.ones(len(pos))
    if 'speech_guard' in cfg:
        from capacity8 import sparse_guard,adjust
        cap=sparse_guard(np.load(OUT/'presence8_test.npz')['levelled'][pos],cfg['speech_guard'])
        factor=adjust(factor,c,cap)
    feat=[]
    for idx,k in enumerate(keys):
        with np.load(OUT/'neutral'/(k+'.npz')) as v:
            h=v['h']
            x=dict(base=h,tar=v['tar'],wi=v['wi'],num=v['num'],cov=v['cov'],zip=zipx[idx])
            for key in {a[0] for a in cfg['params']}:
                family={'B':None,'T':None,'L':'large','O':'large','X':'xls','W':'bert','J':'large','K':'bert','R':'robust'}[key]
                x[key]=h if family is None else alternate_context(h,np.load(OUT/('alt_bf_'+family)/(k+'.npy')))
            assert len(x['tar'])==len(zipx[idx])
            feat.append(x)
    nets=[]
    for label in cfg['params']:
        for k in range(5):
            a=torch.load(A/'heads'/f'{label}_{k}.pt',map_location='cpu',weights_only=True)
            m=(Ordered if label.startswith('O') else Grain)(**a['cfg'])
            m.load_state_dict(a['net'])
            nets.append((label[0],m.eval().to(device)))
    @torch.inference_mode()
    def compute(ix,extra=0):
        rows=[feat[i] for i in ix]
        n=np.array([len(r['tar']) for r in rows])
        nw=np.array([r['wi'][-1]+1 for r in rows])
        width=max(n)+extra
        def tensor(x):return torch.as_tensor(x,device=device)
        def pad(key):
            source=rows[0][key]
            a=np.zeros((len(rows),width,*source.shape[1:]),source.dtype)
            for i,r in enumerate(rows):a[i,:n[i]]=r[key]
            return tensor(a)
        tar=pad('tar');wi=pad('wi');num=pad('num');zipx=pad('zip')
        x=tensor(np.stack([q['cov'] for q in rows]))
        mask=tensor(np.arange(width)[None,:]<n[:,None])
        ctx={k:pad(k) for k,_ in set((a,0) for a,m in nets)}
        with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'):
            outs=[m(tar,wi,num,ctx[k],x,mask,zipx) for k,m in nets]
        a,w,p,o=[torch.stack(u) for u in zip(*outs)]
        g=(a.cpu().numpy()*YS+Y0).clip(0,100).mean(0,dtype=float)
        w=(w.cpu().numpy()*20+80).clip(0,100).mean(0,dtype=float)
        p=p.softmax(-1).cpu().numpy().mean(0,dtype=float)
        o=o.sigmoid().cpu().numpy().mean(0,dtype=float)
        return [single_prediction(g[j],w[j,:nw[j]],np.column_stack([o[j,:nw[j]],evidence[i]]),p[j,:n[j]],c[i],cfg['calibration'])*factor[i] for j,i in enumerate(ix)]
    rng=np.random.default_rng(240617)
    all_results={}
    for batch,extra in [(1,0),(2,5),(7,0),(16,13),(32,0),(48,27)]:
        order=rng.permutation(len(feat))
        grades=np.full(len(feat),np.nan)
        for i in range(0,len(feat),batch):
            ix=order[i:i+batch]
            grades[ix]=compute(ix,extra)
        assert np.isfinite(grades).all()
        if batch==1:ref=grades
        diff=abs(ref-grades)
        result=dict(n=len(grades),extra=extra,median=float(np.median(diff)),max=float(diff.max()),pass_threshold=bool(max(diff)<=.1))
        print(batch,result,flush=True)
        all_results[str(batch)]=result
    (OUT/(pack+'_mixed_'+device+'.json')).write_text(json.dumps(all_results,indent=2),'utf8')
if __name__=='__main__':check(*sys.argv[1:])
