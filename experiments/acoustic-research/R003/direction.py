"""Detect reversed playback from natural and sample-reversed SO training waves.
No numeric grade, text or person identity participates. Threshold from development speakers only."""
from corpus import *
def orient(x):
    z=np.asarray(x[:,1:],dtype='float32').reshape(len(x),-1)
    return np.concatenate([z.mean(0),z.std(0)])
def margin(par,h):
    f=orient(h)
    return float(np.clip((f-par['avg'])/par['std'],-6,6)@par['w']+par['bias'])
def reverse_evidence(normal,flipped):
    # Require a clear within-recording preference for reversed playback. A weak absolute margin
    # alone could be caused by the microphone, speaking style or a low-proficiency learner.
    return bool(flipped-normal>2.)
def extract():
    import torch
    from base_frames import BaseFrames
    enc=BaseFrames()
    rows=[q for q in load_rows() if q['part']!='test']
    records=[]
    d=OUT/'forward'
    d.mkdir(exist_ok=True)
    start=time.perf_counter()
    for i,r in enumerate(rows):
        k=r['id']; f=d/(k+'.npy')
        if not f.exists():
            x=read(DATA/r['wav'])
            a=orient(np.load(OUT/'base'/(k+'.npy')))
            b=orient(enc(x[::-1].copy()))
            temp=f.with_suffix('.temp.npy')
            np.save(temp,np.stack([a,b]))
            temp.replace(f)
        records.append(np.load(f))
        if (i+1)%500==0:print(i+1,round(time.perf_counter()-start,1),flush=True)
    np.savez(OUT/'ori.npz',x=records,dev=[r['part']=='dev' for r in rows],ids=[r['id'] for r in rows])
def train():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    a=np.load(OUT/'ori.npz')
    d=a['dev']
    x=a['x'].reshape(len(d)*2,-1)
    y=np.tile([1,0],len(d))
    tr=np.repeat(~d,2)
    scaler=StandardScaler().fit(x[tr])
    x=scaler.transform(x).clip(-6,6)
    clf=LogisticRegression(max_iter=800,C=.01,tol=1e-7).fit(x[tr],y[tr])
    decision=clf.decision_function(x)
    dev_ok=decision[~tr & (y==1)]
    # Decision margin is positive for likely natural speech. Preserve all unmodified dev samples with margin.
    limit=min(-.25,float(dev_ok.min())-.5)
    par=dict(w=clf.coef_[0],bias=clf.intercept_[0],avg=scaler.mean_,std=scaler.scale_,cut=limit)
    np.savez(OUT/'direction.npz',**par)
    print('reject if below',limit)
    for name,m in [('fit',tr),('dev',~tr)]:
        for label in (1,0):
            scores=decision[m & (y==label)]
            print(name,label,'rejects',sum(scores<limit),len(scores),'quantiles',np.round(np.percentile(scores,[0,1,50,99,100]),2))
    for r in np.where(d)[0][:10]:
        k=a['ids'][r]
        assert abs(margin(par,np.load(OUT/'base'/(k+'.npy')))-decision[2*r])<1e-4
if __name__=='__main__':
    import sys
    if sys.argv[1]=='extract':extract()
    elif sys.argv[1]=='train':train()
    else:raise ValueError('extract|train')
