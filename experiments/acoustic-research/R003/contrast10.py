"""Training-only linked comparisons. Do not substitute these for repeated full utterances."""
from corpus import *
from fit9 import B,combine
from itertools import combinations
from collections import defaultdict
import sys
def comparisons():
    rows=[r for r in load_rows() if r['split']=='train']
    u=np.load(OUT/'targets_train.npz')
    g=defaultdict(list);h=defaultdict(list)
    nw=u['nw'];pos=nw.cumsum()-nw
    assert np.array_equal(u['ids'],[r['id'] for r in rows])
    for i,r in enumerate(rows):
        a=r['reference'].split();assert len(a)==nw[i]
        for k,w in enumerate(a):g[(r['speaker'],w)].append((i,pos[i]+k))
        h[r['speaker']].append(i)
    word_ix=np.array([(a,b) for v in g.values() for (i,a),(j,b) in combinations(v,2) if i!=j])
    sent_ix=np.array([p for v in h.values() for p in combinations(v,2)])
    assert len(sent_ix)==23750 and len(word_ix)==10879
    return word_ix,sent_ix,u
def score(y,p,ix,lo,hi):
    a,b=ix.T
    diff=y[b]-y[a];d=p[b]-p[a]
    keep=abs(diff)<=lo;big=abs(diff)>=hi
    return dict(n=len(a),n_tied=int(keep.sum()),n_large=int(big.sum()),delta_mae=float(abs(diff-d).mean()),
        tied50=float(np.median(abs(d[keep]))),tied95=float(np.percentile(abs(d[keep]),95)),
        large_delta_mae=float(abs(diff[big]-d[big]).mean()),large_direction=float((np.sign(diff[big])==np.sign(d[big])).mean()),
        large_mid_pred=float(np.median(abs(d[big]))),large_mid_true=float(np.median(abs(diff[big]))))
def main(names):
    w,s,u=comparisons()
    for name in names:
        val=np.load(B/(name+'_dev.npz'))
        data=combine(name.split('_'))
        assert np.array_equal(val['ids'],data['ids'])
        def word(z):return z[np.arange(z.shape[1])[None,:]<data['nw'][:,None]]
        grades=u['wf'].mean(1)*10.
        mw=word(data['word'])
        p=val['p'];y=val['y']
        full=score(y,p,s,2.000001,9.999999)
        raw=score(y,data['pred'][:,0],s,2.000001,9.999999)
        sub=score(grades,mw,w,4.000001,29.999999)
        allinfo=dict(sentence=full,uncalibrated=raw,word=sub,source='train out-of-fold, different sentences, common-speaker word pairs')
        for view in ('edge_','alt_'):
            if not all(view+'pred' in np.load(B/n/'oof.npz') for n in name.split('_')):continue
            pert=combine(name.split('_'),view=view)
            e=abs(pert['pred'][:,0]-data['pred'][:,0])
            allinfo[view]=dict(mean=float(e.mean()),p95=float(np.percentile(e,95)),low_p95=float(np.percentile(e[y<40],95)),
                word_p95=float(np.percentile(abs(word(pert['word'])-mw),95)))
        print(name,'within speaker MAE, tied95, direction, word MAE, tied95, direction',*[round(x[k],4) for x in [full,sub] for k in ['delta_mae','tied95','large_direction']],
            'perturb p95',*[round(allinfo[view]['p95'],3) for view in ('edge_','alt_') if view in allinfo],flush=True)
        (B/(name+'_contrast.json')).write_text(json.dumps(allinfo,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':main(sys.argv[1:])
