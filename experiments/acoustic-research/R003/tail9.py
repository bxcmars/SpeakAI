"""Attribution of within-pair differences. Diagnostic only. Never supplies targets or weights."""
from fit9 import *
def pairs(data):
    book=[json.loads(s) for s in (OUT/'runtime8_learners_cpu.jsonl').read_text('utf8').splitlines()]
    d={(r['actor'],r['statement'],r['rep']):r for r in book}
    assert len(book)==len(d)==144
    keys=sorted(set(k[:2] for k in d))
    group=[(d[s,k,1],d[s,k,2]) for s,k in keys if None not in (d[s,k,1]['research_score'],d[s,k,2]['research_score'])]
    ix={k:i for i,k in enumerate(data['ids'])}
    return group,np.array([[ix[t['key']] for t in row] for row in group]).T
def analyze(name):
    from audit9 import evidence
    cfg=json.loads((B/(name+'_cal.json')).read_text('utf8'))
    data=combine(cfg['models'],'learn')
    group,(i,j)=pairs(data)
    base,new,cap,vad=evidence('learn')
    score=apply(data,base,cfg['params'])
    z=basis(data,base)*cfg['params']['weights']
    p=adjust(score,base,cap)
    assert np.allclose(p,np.load(B/f'{name}_pred.npz')['fixed_learn'])
    overall,acc,flu,pros,frac=data['pred'].T
    raw=.3*overall+.70*(.008*acc*base+.1*(flu+pros))
    a,b=np.diff(z[[i,j]],axis=0)[0][:,:9].sum(1),np.diff(z[[i,j]],axis=0)[0][:,9:].sum(1)
    nav=np.arange(20)[None,:]<data['nw'][:,None]
    w=(data['word']*nav).sum(1)/data['nw']
    ds=dict(total=p[j]-p[i],pre=raw[j]-raw[i],overall=overall[j]-overall[i],accuracy=acc[j]-acc[i],
       fluency=flu[j]-flu[i],prosody=pros[j]-pros[i],coverage=base[j]-base[i],words=w[j]-w[i],curve=a,extra=b,
       duration=vad[j]-vad[i],guard=(p-score)[j]-(p-score)[i])
    assert np.allclose(ds['total'],ds['curve']+ds['extra']+ds['guard'])
    report={}
    for key,v in ds.items():
        report[key]=dict(median=float(np.median(abs(v))),p95=float(np.percentile(abs(v),95)),max=float(max(abs(v))),n8=int(sum(abs(v)>8)))
        print(key,*[round(e,2) for e in report[key].values()])
    cases=[]
    print('phrase, first, second, total, raw, overall, accuracy, flu, pros, cover, word, curve, extra, duration, guard')
    for k in np.argsort(-abs(ds['total'])):
        r,s=group[k];rec=dict(phrase=r['statement'],key=r['key'],first=float(p[i[k]]),second=float(p[j[k]]),**{key:float(v[k]) for key,v in ds.items()})
        cases.append(rec)
        if abs(ds['total'][k])>=6:print(rec['phrase'],*[round(v,2) for v in list(rec.values())[2:]])
    (B/(name+'_tail.json')).write_text(json.dumps(dict(stats=report,cases=cases),indent=2,allow_nan=False),'utf8')
if __name__=='__main__':
    for name in sys.argv[1:]:analyze(name)
