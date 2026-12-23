"""Speaker partitions plus independent annotation diagnostics. Ratings never enter the feature path."""
from frames import *
from collections import Counter
AXES=('overall','pronunciation_accuracy','fluency','prosody','completeness')
def load_rows():
    assert sha(MAN)=='9b2bdd1f459fe16ef8b9f1e594df6d5a727d038415abcdbe421c33f3bdeefe27'
    rows=json.loads(MAN.read_text(encoding='utf-8-sig'))['recordings']
    salt='SpeakAI-Pronunciada-2026-12-v1'
    train=sorted(set(z['speaker'] for z in rows if z['split']=='train'),key=lambda s:hashlib.sha256(f'{salt}:{s}'.encode()).hexdigest())
    dev=set(train[:round(len(train)*.25)])
    seen=set()
    for r in rows:
        assert r['id'] not in seen and r['source']=='human'
        seen.add(r['id'])
        assert (r['speaker'] in train)==(r['split']=='train')
        r['part']='dev' if r['speaker'] in dev else ('fit' if r['speaker'] in train else 'test')
        rr=r['ratings']
        raw=r['raw']
        targets=[[z[a] for z in rr] for a in AXES[:2]]+[[v*k for v in raw[key]] for key,k in [('fluency',10),('prosodic',10),('completeness',100)]]
        v=np.asarray(targets,dtype=float)
        assert v.shape==(5,5) and v.min()>=0 and v.max()<=100
        r['y']=v.mean(1)
        r['raters']=v
    assert len(rows)==5000
    return sorted(rows,key=lambda r:r['id'])
def old():
    rows={}
    for part,file in [('train','train'),('test','final')]:
        path=LOCAL/'reports/pronunciada'/(file+'-fp16.jsonl')
        meta=json.loads(path.with_suffix('.jsonl.meta.json').read_text())
        assert meta['split']==part and meta['manifest_sha256']==sha(MAN) and meta['release']=='1.3.0'
        for line in path.read_text('utf8').splitlines():
            z=json.loads(line)
            if z['split']!=part:continue
            rows[z['id']]=z
    assert len(rows)==5000
    return rows
def eligible(z):
    return bool(z['timings_valid'] and z['predictions'].get('overall') is not None and .8<=z['duration_seconds']<=15 and 1<=z['word_count']<=20)
def scores(y,p,sp):
    y=np.asarray(y,float);p=np.asarray(p,float)
    assert np.isfinite(y+p).all()
    _,g,c=np.unique(sp,return_inverse=True,return_counts=True)
    w=1/c[g]
    err=p-y
    mae=np.bincount(g,weights=abs(err))/c
    b=np.cov(p,y,aweights=w)
    return dict(n=len(y),speakers=len(c),MAE=mae.mean(),PCC=b[0,1]/np.sqrt(max(b[0,0]*b[1,1],1e-15)),worst=mae.max(),top5=np.sort(mae)[-5:].mean(),lowBias=err[y<60].mean() if (y<60).any() else 0.,lowMAE=abs(err[y<60]).mean() if (y<60).any() else 0.,highBias=err[y>=80].mean() if (y>=80).any() else 0.,bias=np.average(err,weights=w),rmse=np.average(err**2,weights=w)**.5)
def summary(d):
    return ' '.join(k+'='+str(round(float(v),3)) for k,v in d.items())
def reliability(x):
    # two-way absolute agreement variance estimates, balanced rater positions
    n,k=x.shape
    mu=x.mean()
    msr=k*((x.mean(1)-mu)**2).sum()/(n-1)
    msc=n*((x.mean(0)-mu)**2).sum()/(k-1)
    mse=((x-x.mean(0)-x.mean(1,keepdims=True)+mu)**2).sum()/((n-1)*(k-1))
    return {'gap':np.ptp(x,axis=1).mean(),'span':np.ptp(x.mean(1)),'ICC_A1':(msr-mse)/(msr+(k-1)*mse+k*(msc-mse)/n),'ICC_A5':(msr-mse)/(msr+(msc-mse)/n),'expertMAE':abs(x-x.mean(1,keepdims=True)).mean()*k/(k-1),'gap_after_offset_diagnostic':np.ptp(x-x.mean(0),axis=1).mean()}
if __name__=='__main__':
    rows=load_rows()
    oldrows=old()
    for r in rows:
        z=oldrows[r['id']]
        assert r['speaker']==z['speaker'] and abs(z['labels']['overall']-r['y'][0])<1e-5
    for part in ['fit','dev','test']:
        rr=[r for r in rows if r['part']==part]
        ratings=np.stack([r['raters'] for r in rr])
        for label,mask in [('all',np.ones(len(rr),bool)),('paired',np.array([eligible(oldrows[r['id']]) for r in rr]))]:
            print(part,label,mask.sum(),summary(reliability(ratings[mask,0])),ratings[mask,0].mean(0).round(2))
        z=ratings.transpose(0,2,1).reshape(-1,5)
        coef=np.linalg.lstsq(z[:,1:],z[:,0],rcond=None)[0]
        print('label relations diagnostic only',coef.round(5),np.percentile(abs(z[:,1:]@coef-z[:,0]),[0,50,95,100]))
        print('scores',np.percentile(ratings[:,0].mean(1),[0,5,25,50,75,95,100]))

