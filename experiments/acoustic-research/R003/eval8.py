"""Apply a training-frozen model to the historical test, including files rejected by the runtime."""
from fit8_final import *
from capacity8 import adjust,sparse_guard
from scale7 import word_signal
from corpus import load_rows,sha,summary,old,eligible
from sklearn.metrics import average_precision_score,roc_auc_score
from collections import Counter
import sys
def evaluate(version):
    path=OUT/('cal'+version+'.json')
    c=json.loads(path.read_text('utf8'))
    assert c['cover_sha256']==sha(OUT/'occupancy_frozen.npz')
    assert all(sha(OUT/k)==v for k,v in c['additional'].items())
    for h in c['params']:
        assert c['train_source'][h]==sha(OUT/FOLDERS[h[0]]/('oof'+h[1:]+'.npz'))
    values=tensors(c['params'],False)
    before=calibrated(*values,c['calibration'])
    audio=np.load(OUT/'presence8_test.npz')
    cap=sparse_guard(audio['levelled'],c['speech_guard'])
    p=adjust(before,values[-1],cap)
    assert np.isfinite(p).all()
    z=np.load(OUT/'targets_test.npz')
    ords=word_signal(values[2])
    conf=ords[np.isfinite(ords)]
    assert len(conf)==len(z['wf'])
    truth=(z['wf']<6).sum(1)>=3
    flags=conf>=c['review_cut']
    target=z['wf'].mean(1)*10
    word=values[1][np.isfinite(values[1])]
    words=dict(n=len(truth),truth=int(truth.sum()),flagged=int(flags.sum()),true_positives=int(sum(truth&flags)),
         precision=float(truth[flags].mean()),recall=float(flags[truth].mean()),average_precision=float(average_precision_score(truth,conf)),
         roc_auc=float(roc_auc_score(truth,conf)),word_PCC=float(np.corrcoef(word,target)[0,1]),word_MAE=float(abs(word-target).mean()))
    rows=[r for r in load_rows() if r['part']=='test']
    ids=[r['id'] for r in rows]
    assert list(z['ids'])==ids==list(audio['ids'])
    y=np.array([r['y'][0] for r in rows])
    sp=np.array([r['speaker'] for r in rows])
    prev=old()
    same=np.array([eligible(prev[k]) for k in ids])
    raw=metrics(y,before,sp,c['train_mean'])
    all_reports={'without_guard':raw}
    print('without_guard',raw['MAE'],raw['under40']['positive_mean'], 'changed by guard',int(sum(abs(p-before)>.01)))
    for name,mask in [('all',np.ones(len(p),bool)),('same',same)]:
        r=metrics(y[mask],p[mask],sp[mask],c['train_mean'])
        print(name,summary({k:r[k] for k in ['n','MAE','PCC','worst','top5','improvement','bias']}),r['checks'])
        print('under40',summary(r['under40']))
        print('mid',r['bins']['40']['signed_mean'],r['bins']['40']['MAE'])
        all_reports[name]=r
    print('word',summary(words))
    np.savez(OUT/f'selected{version}.npz',p=p,before=before,cap=cap,ids=ids,confidence=conf,truth=truth,flag=flags,completion=values[-1])
    (OUT/('history'+version+'.json')).write_text(json.dumps(dict(words=words,config=sha(path),results=all_reports),indent=2,allow_nan=False),'utf8')
if __name__=='__main__':evaluate(sys.argv[1])
