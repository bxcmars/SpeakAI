"""Predeclared OOF selection on the 125 official training speakers only."""
from calibrate import *
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
G=OUT/'grainfolds'
def stacks(train=True):
    x=preds(sets='train' if train else 'test')
    src='oof' if train else 'test'
    gs=[dict(np.load(G/f'{src}{j}.npz')) for j in range(4)]
    z=np.load(OUT/('targets_train.npz' if train else 'targets_test.npz'))
    for q in gs:assert np.array_equal(q['ids'],z['ids'])
    ok=np.arange(20)[None,:]<z['nw'][:,None]
    phon=np.arange(gs[0]['phones'].shape[1])[None,:]<z['n'][:,None]
    known=np.min(z['ph'],1)>=0
    human=np.stack([np.sum(z['ph']==j,axis=1)/5 for j in range(3)],axis=1)
    d={'pred':np.stack([g['pred'] for g in gs]),'ordinal':np.stack([g['ordinal'][ok] for g in gs]),
       'word':np.stack([g['word'][ok] for g in gs]),'phones':np.stack([g['phones'][phon] for g in gs])}
    return x,d,z['wf'],z['nw'],human,known
def word_audit(j,d,wf,human,known):
    ords=d['ordinal'][j].mean(0)
    word=d['word'][j].mean(0)
    ph=d['phones'][j].mean(0)
    y=wf.mean(1)*10
    q=np.mean(wf<6,axis=1)>=.6
    pq=human[known,0]>=.6
    return dict(wordMAE=round(float(abs(word-y).mean()),3),wordPCC=round(float(np.corrcoef(y,word)[0,1]),3),
      wordAP=round(float(ap(q,ords[:,1])),4),wordAUC=round(float(auc(q,ords[:,1])),4),
      phoneAP=round(float(ap(pq,ph[known,0])),4),phoneAUC=round(float(auc(pq,ph[known,0])),4))
def estimate(o,grain,params,coverage):
    a,b=params['base'],params['grain']
    allx=[o[i] for i in a]+[grain['pred'][i] for i in b]
    return compose(np.mean(allx,axis=0),coverage)
def intervals(y,p):
    out=[]
    for a,b in [(0,60),(60,75),(75,85),(85,101)]:
        m=(p>=a)&(p<b)
        lo,hi=np.percentile(y[m]-p[m],[5,95])
        out.append([a,b,int(m.sum()),float(lo),float(hi)])
    return out
def choose():
    o,g,w,n,h,k=stacks()
    z=data('train')
    cov=oof(z,.1)
    rows=[q for q in load_rows() if q['part']!='test']
    y=np.array([r['y'][0] for r in rows])
    sp=np.array([r['speaker'] for r in rows])
    options=[]
    for name,a,b in [('previous',[0,1,2,3],[]),('separate',[],[0,1]),('all',[],[0,1,2,3]),('conv',[],[0,2]),
      ('blend_light',[0,1],[0,1]),('blend_conv',[0,2],[0,2]),('blend_zip',[2,3],[2,3]),('blend_all',[0,1,2,3],[0,1,2,3])]:
        p={'name':name,'base':a,'grain':b}
        q=estimate(o,g,p,cov)
        objval,slope,intercept,metrics=pick(y,sp,q)
        params=dict(**p,objective=objval,slope=float(slope),intercept=float(intercept),**metrics)
        options.append(params)
        print(name,round(objval,4),summary(metrics),flush=True)
    choice=min(options,key=lambda x:x['objective'])
    # Prefer 20 heads max for latency unless the 40-head option improves the objective by at least 0.04.
    fast=min(options[:-1],key=lambda x:x['objective'])
    if fast['objective']<=choice['objective']+.04:choice=fast
    # Eliminate the extra acoustic branch where the objective penalty is at most 0.075.
    light=min([p for p in options if p['name'] in ['separate','blend_light']],key=lambda p:p['objective'])
    if light['objective']<=min(p['objective'] for p in options)+.075:choice=light
    print('choice',choice['name'])
    aux=[]
    for js in [[0],[0,1],[0,2],[2,3],[0,1,2,3]]:
        metrics=word_audit(js,g,w,h,k)
        aux.append(dict(js=js,**metrics))
        print('evidence',js,metrics)
    # Word evidence model. Only introduce extra heads if they materially improve OOF precision.
    best=max(aux,key=lambda a:a['wordAP'])
    available=choice['grain']
    if available:
        same=next(v for v in aux if v['js']==available)
        if same['wordAP']>=best['wordAP']-.025:best=same
    if not available:
        best=max((v for v in aux if len(v['js'])<=2),key=lambda a:a['wordAP'])
    q=estimate(o,g,choice,cov)
    p=np.clip(q*choice['slope']+choice['intercept'],0,100)
    recipe=dict(recipe=choice,models=choice['base'],grain=choice['grain'],evidence=best['js'],train_mean=float(y.mean()),
          intervals=intervals(y,p),word_target='at least three of five word accuracy grades below 6/10')
    # Use minimum score cut for 65% precision with >=2% target words flagged on OOF predictions.
    confidence=g['ordinal'][best['js']].mean(0)[:,1]
    truth=np.mean(w<6,axis=1)>=.6
    idx=np.argsort(-confidence)
    precision=np.cumsum(truth[idx])/np.arange(1,len(idx)+1)
    allowed=np.where((precision>=.65)&(np.arange(len(idx))+1>=.02*len(idx)))[0]
    cut=float(confidence[idx[allowed[-1]]]) if len(allowed) else 2.
    recipe['review_cut']=cut
    flag=confidence>=cut
    print('review evidence',best['js'],cut,flag.sum(),truth[flag].mean() if flag.any() else 'withheld')
    (OUT/'cal3.json').write_text(json.dumps(recipe,indent=2),'utf8')
    (OUT/'search3.json').write_text(json.dumps({'scores':options,'evidence':aux},indent=2),'utf8')
    np.savez(OUT/'oof3.npz',p=p,y=y,sp=sp,coverage=cov)
if __name__=='__main__':choose()
