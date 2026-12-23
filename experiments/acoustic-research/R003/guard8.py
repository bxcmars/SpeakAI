"""Two-channel safety margin. Historical rerun is diagnostic only."""
from capacity8 import *
from frames import OUT,json,sha
def determine():
    x=np.load(OUT/'presence8_train.npz')['levelled']
    z=np.load(OUT/'targets_train.npz')
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    full=z['raters'][:,4].mean(1)>=95
    p=json.loads((OUT/'capacity8_fit.json').read_text('utf8'))['results'][0]['params']
    assert p['units']=='combined'
    def frozen(fit):
        q={**p}
        n=np.sqrt(x[:,0]*x[:,1]);rate=x[:,10]/n
        q['refs']=np.percentile(x[fit][:,[2,3,8,9,10]]/n[fit,None],p['percentile'],axis=0).tolist()
        q['floor_cap']=float(capacity(x[fit],q).min())
        q['floor_time']=float(rate[fit].min())
        return q
    pred=np.zeros(len(x))
    for k in range(5):
        t=fold==k
        par=frozen(full&~t)
        pred[t]=sparse_guard(x[t],par)
    par=frozen(full)
    assert sparse_guard(x[full],par).min()>99.9999
    print('training CV at risk',sum(pred[full]<99.9999),pred[full].min())
    c=np.load(OUT/'controls8.npz')
    for k in ['prefix','suffix','silence','original','attenuate']:
        m=c['kind']==k
        f=sparse_guard(c['x'][m],par)
        print(k,m.sum(),np.round(np.percentile(f,[0,25,50,95]),1),'detected',sum(f<99.9999))
    print(par)
    return par
def single(version,par):
    q=np.load(OUT/('selected'+version+'.npz'))
    a=np.load(OUT/'presence8_test.npz')
    assert np.array_equal(a['ids'],q['ids'])
    y=np.load(OUT/'targets_test.npz')['raters'][:,0].mean(1)
    low=y<40
    cap=sparse_guard(a['levelled'],par)
    h=adjust(q['p'],q['completion'],cap)
    print(version,'touched',sum(h<q['p']-.01),'normal affected',sum((h<q['p']-.01)&~low),'absolute',abs(y-h).mean(),'low',np.mean(np.maximum(0,h[low]-y[low])),flush=True)
    print(np.c_[y,q['p'],h,cap][h<q['p']-.01].round(1))
if __name__=='__main__':
    dest=OUT/'guard8.json'
    par=determine()
    if dest.exists():assert par==json.loads(dest.read_text('utf8'))
    else:dest.write_text(json.dumps(par,indent=2),'utf8')
    single('7',par)

