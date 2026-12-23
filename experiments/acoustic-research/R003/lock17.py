"""Freeze one on-device candidate before any fresh repeat measurements."""
from fit9 import *
from repetition17 import record,VERSION
def write_once(path,value):
    if path.exists():
        if path.read_bytes()!=value:raise ValueError(f'Locked item conflict {path}')
    else:
        with path.open('xb') as f:f.write(value)
def freeze():
    name='e1_e2'
    cfg=json.loads((B/f'{name}_cal.json').read_text('utf8'))
    ids=cfg['models']
    assert ids==['e1','e2']
    for key,expected in cfg['source'].items():assert sha(B/key/'oof.npz')==expected
    u=np.load(B/(name+'_dev.npz'));y=u['y'];p=u['p']
    train=combine(ids)
    z=np.load(OUT/'targets_train.npz')
    assert np.array_equal(u['ids'],train['ids']) and np.array_equal(z['ids'],u['ids'])
    assert np.max(abs(y-z['raters'][:,0].mean(1)))<.0001
    assert metrics(y,p,u['sp'],cfg['mean'])['performance_pass']
    intervals=[]
    for low,high in [(0,60),(60,75),(75,85),(85,101)]:
        m=(p>=low)&(p<high)
        intervals.append([low,high,int(m.sum()),*np.percentile(y[m]-p[m],[5,95]).tolist()])
    truth=(z['wf']<6).sum(1)>=3
    probs=train['ordinal'][:,:,2][np.arange(20)[None,:]<z['nw'][:,None]]
    idx=np.argsort(-probs)
    count=np.arange(1,len(idx)+1)
    precision=np.cumsum(truth[idx])/count
    mask=(precision>=.65)&(count>=.02*len(count))
    threshold=float(probs[idx[np.flatnonzero(mask)[-1]]])
    emit=probs>=threshold
    assert truth[emit].mean()>=.65
    version='9'
    result=dict(version=version,proposal=name,params=ids,calibration=cfg['params'],speech_guard=cfg['guard'],train_mean=cfg['mean'],
      train_source=cfg['source'],cv=cfg['cv'],intervals=intervals,review_cut=threshold,cv_flags=int(emit.sum()),
      cv_precision=float(truth[emit].mean()),cv_recall=float(emit[truth].mean()),word_target='at least three of five expert word grades below 6/10',
      stability_protocol=VERSION,formal_enabled=False,coverage='original frozen occupancy',
      assets={f'{s}_{k}.pt':sha(B/s/f'fold{k}.pt') for s in ids for k in range(5)},
      additional={n:sha(OUT/n) for n in ['evidence9.py','scale9.py','fit9.py','data9.py','occupancy_frozen.npz','train9.py','guard8.json','capacity8.py']},
      old_inventory=sha(OUT/'runtime8/assets/sha256.json'),old_asr=sha(OUT/'runtime8/reference-asr/inventory.json'))
    dest=OUT/'cal9.json'
    write_once(dest,json.dumps(result,indent=2,allow_nan=False).encode())
    print('locked',sha(dest),threshold,result['cv_precision'],result['cv_recall'])
def retag():
    out={}
    for path in B.glob('*_audit.json'):
        d=json.loads(path.read_text('utf8'))
        if not d.get('fixed',{}).get('learner'):continue
        z=d['fixed']['learner']
        out[path.stem]=dict(sha256=sha(path),old=z['pass_study_targets'],**record(z),median=z['absolute_median'],p95=z['absolute_p95'],drift=z['signed_mean'],coverage=z['coverage'])
    for path in OUT.glob('runtime[578]_learners_*.json'):
        z=json.loads(path.read_text('utf8'))
        out[path.stem]=dict(sha256=sha(path),old=z['pass_study_targets'],**record(z),median=z['absolute_median'],p95=z['absolute_p95'],drift=z['signed_mean'],coverage=z['coverage'])
    print('retagged',len(out),[(k,round(z['p95'],3),z['pass_study_targets']) for k,z in out.items()])
    write_once(OUT/'historical_repeats_dec18.json',json.dumps(out,indent=2,allow_nan=False,sort_keys=True).encode())
if __name__=='__main__':freeze();retag()
