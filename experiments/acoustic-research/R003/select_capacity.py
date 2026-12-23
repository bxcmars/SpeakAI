"""Fit only on training speakers. No natural or generated overall grade is used to determine the activity thresholds."""
from capacity8 import *
from frames import OUT,json,sha
def select():
    a=np.load(OUT/'presence8_train.npz')
    z=np.load(OUT/'targets_train.npz')
    x=a['levelled']
    assert np.array_equal(z['ids'],a['ids'])
    full=z['raters'][:,4].mean(1)>=95
    assert full.sum()==2421
    c=np.load(OUT/'occupancy_oof.npz')['coverage']
    controls=np.load(OUT/'controls8.npz')
    assert set(controls['ids'])<=set(z['ids'][full])
    idx={k:i for i,k in enumerate(z['ids'])}
    m=controls['kind']=='original'
    assert np.allclose(controls['x'][m],x[[idx[k] for k in controls['ids'][m]],:12])
    results=[]
    for units,n in [('vowel',x[:,1]),('phone',x[:,0]),('combined',np.sqrt(x[:,0]*x[:,1]))]:
        d=x[:,[2,3,8,9,10]]/n[:,None]
        for perc in [1,2.5,5,7.5,10]:
            ref=np.percentile(d[full],perc,axis=0)
            for weights in [[.1,.2,.05,.15,.5],[.2,.2,.15,.25,.2],[0,.35,.2,0,.45],[.3,.35,.1,.1,.15],[0,.2,.15,0,.65],[0,.5,0,0,.5],[0,.1,.3,.3,.3]]:
                par=dict(refs=ref.tolist(),weights=weights,units=units,percentile=perc)
                assert np.isclose(sum(weights),1.)
                cap=capacity(x,par)
                delta=(c-np.minimum(cap,c))[full]
                bad=int(((cap<80)&full&(c>=80)).sum())
                change=capacity(controls['x'],par)-100*controls['retained']
                val={k:float(np.mean(abs(change[controls['kind']==k]))) for k in np.unique(controls['kind'])}
                metric=(val['prefix']+val['suffix'])/2
                obj=dict(params=par,controls=val,retention_mae=metric,deficit=float(delta.mean()),affected=int((delta>0).sum()),
                   affected_below80=bad,ok=bool(delta.mean()<=.15 and bad<=.002*full.sum()))
                results.append(obj)
    results=sorted(results,key=lambda e:(not e['ok'],e['retention_mae']))
    print(sum(r['ok'] for r in results),'/',len(results))
    print(results[0])
    assert results[0]['ok']
    p=OUT/'capacity8_fit.json'
    data=json.dumps(dict(controls_sha=sha(OUT/'controls8.npz'),train_sha=sha(OUT/'presence8_train.npz'),results=results),indent=2)
    if p.exists():assert p.read_text('utf8')==data
    else:p.write_text(data,encoding='utf8')
    print(sha(p))
if __name__=='__main__':select()
