"""Rebuild the frozen V9 all-recording comparison, never retrain or filter."""
from audit9 import *
def select():
    key=OUT/'cal9.json'
    assert sha(key)=='6a1462e167a09c90802a3c25b58ea3d704ade1c3c2c53225b3483456f7681d00'
    cfg=json.loads(key.read_text('utf8'))
    assert all(sha(B/k/'oof.npz')==v for k,v in cfg['train_source'].items())
    assert all(sha(OUT/'runtime9/assets/heads'/k)==v for k,v in cfg['assets'].items())
    a=combine(cfg['params'],'test')
    c,_,cap,vad=evidence('test')
    before=apply(a,c,cfg['calibration']);p=adjust(before,c,cap)
    old=np.load(B/'e1_e2_pred.npz')
    assert np.array_equal(old['ids'],a['ids']) and len(p)==len(set(a['ids']))==2500
    assert np.max(abs(old['fixed']-p))<1e-6 and np.max(abs(old['fixed_before']-before))<1e-6
    assert np.array_equal(cap,old['cap'])
    save=dict(ids=a['ids'],p=p,before=before,completion=c,cap=cap,y=old['y'],sp=old['sp'],vad=vad)
    target=OUT/'selected9.npz'
    if not target.exists():np.savez(target,**save)
    with np.load(target) as f:assert all(np.array_equal(f[k],v) for k,v in save.items())
    print('frozen',sha(target),'n',len(p),'changed guard',int(np.sum(abs(before-p)>1e-6)))
if __name__=='__main__':select()
