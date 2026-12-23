from corpus import *
def mask_info(sets='test'):
    rows=[r for r in load_rows() if (r['part']=='test')==(sets=='test')]
    y=np.array([q['y'][0] for q in rows])
    s=np.array([q['speaker'] for q in rows])
    oo=old()
    same=np.array([eligible(oo[q['id']]) for q in rows])
    passed={}
    for name in ('fit','dev','test'):
        with np.load(OUT/f'consistency_{name}.npz') as t:passed.update(dict(zip(t['ids'],t['keep'])))
    ok=np.array([passed[q['id']] for q in rows])
    return y,s,same,ok
def preds(folder='cleanfolds',sets='test'):
    dr=OUT/folder
    if sets=='test':
        with np.load(dr/'test_replay.npz') as z:return np.stack([z[str(i)] for i in range(4)])
    return np.stack([np.load(dr/('oof%d.npz'%i))['pred'] for i in range(4)])
if __name__=='__main__':
    y,s,same,ok=mask_info()
    tr,_,_,_=mask_info('train')
    for name,idx in [('base',[0,1]),('zip',[2,3]),('all',[0,1,2,3])]:
        raw=preds()[idx,:,0].mean(0)
        prior=preds(sets='train')[idx,:,0].mean(0)
        for gain in [0,1.10]:
            pred=raw if gain==0 else np.clip(tr.mean()+gain*(raw-prior.mean()),0,100)
            for tag,mask in [('raw',s!=''),('same',same),('matched',ok)]:
                print(name,gain,tag,summary(scores(y[mask],pred[mask],s[mask])))

