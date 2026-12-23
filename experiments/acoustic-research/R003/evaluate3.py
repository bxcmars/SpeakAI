"""One frozen score + word evidence probe. Does not train on test items."""
from select3 import *
def eval3():
    meta=json.loads((OUT/'cal3.json').read_text('utf8'))
    o,g,wf,n,h,k=stacks(False)
    cfg=meta['recipe']
    cov=np.load(OUT/'archive-r003.2/selected.npz')['completion']
    raw=estimate(o,g,cfg,cov)
    full=np.clip(raw*cfg['slope']+cfg['intercept'],0,100)
    y,sp,same,ok=mask_info()
    for name,mask in [('raw',np.ones_like(y,dtype=bool)),('same',same),('match',ok)]:
        print(name,summary(scores(y[mask],full[mask],sp[mask])))
    e=meta['evidence']
    pr=g['ordinal'][e].mean(0)[:,1]
    flag=pr>=meta['review_cut']
    truth=(wf<6).sum(1)>=3
    np.savez(OUT/'selected3.npz',p=full,completion=cov,flag=flag,truth=truth,confidence=pr)
    before=word_audit(e,g,wf,h,k)
    before.update(num_words=len(wf),target_count=int(truth.sum()),flags=int(flag.sum()),right=int(sum(truth&flag)),precision=float(truth[flag].mean()),recall=float(flag[truth].mean()))
    prev=np.load(OUT/'archive-r003.2/selected.npz')['p']
    print('word',before)
    compar={}
    for name,q in [('v2',prev),('v3',full)]:
        compar[name]=scores(y,q,sp)
        print(name,'MAE',abs(q-y).mean(),'low',abs(q[y<40]-y[y<40]).mean(),'worst',compar[name]['worst'])
    (OUT/'words3.json').write_text(json.dumps({'words':before,'raw':compar},indent=2),'utf8')
if __name__=='__main__':eval3()
