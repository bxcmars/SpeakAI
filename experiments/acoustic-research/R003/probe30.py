"""Use only the genuine training ratings. Compare matched word budgets across five speaker folds."""
from errors29 import cases
from corpus import *
from fit9 import B,combine
from measure9 import scores_of
from sklearn.linear_model import LogisticRegression
def observed(part):
    rows=[r for r in load_rows() if (r['part']=='test')==(part=='test')]
    z=np.load(OUT/f'targets_{part}.npz')
    assert np.array_equal(z['ids'],[r['id'] for r in rows])
    w=[e for r in rows for e in r['raw']['words']]
    ins=np.array([['[' in s for s in e['phones']] for e in w])
    end=np.array([[s.strip().endswith(']') for s in e['phones']] for e in w])
    start=np.array([[s.strip().startswith('[') for s in e['phones']] for e in w])
    inside=np.array([[' [' in s and not s.strip().endswith(']') for s in e['phones']] for e in w])
    acc=np.array([e['accuracy'] for e in w]);assert np.array_equal(z['wf'],acc)
    v=(acc<4)
    return dict(added=ins.sum(1),severe=v.sum(1)>=3,perfect=(acc==10).sum(1)>=4,tail=end,begin=start,mid=inside,any=ins,
        correct=~v&ins,wrong=v&ins)
def learn(x,fold,y):
    res=np.empty(len(y))
    for k in range(5):
        tr=fold!=k
        mu=x[tr].mean(0);sig=x[tr].std(0).clip(.0001)
        t=((x-mu)/sig).clip(-6,6)
        model=LogisticRegression(C=.015,max_iter=500,tol=1.e-6)
        model.fit(t[tr],y[tr])
        res[~tr]=model.predict_proba(t[~tr])[:,1]
    return res
def main():
    a=np.load(B/'train.npz');raw=np.load(B/'insert30_train.npz')
    assert np.array_equal(a['ids'],raw['ids'])
    fold=np.repeat(np.load(OUT/'cleanfolds/oof0.npz')['fold'],a['nw'])
    obs=observed('train')
    evidence=raw['word'].astype(float)
    word=a['margins'].astype(float)
    assert not word[:,4].any()
    u=combine(['e1','e2'])
    assert np.array_equal(a['ids'],u['ids'])
    mask=np.arange(20)[None,:]<a['nw'][:,None]
    neural=np.c_[u['word'][mask],u['ordinal'][mask],np.log(u['ordinal'][mask].clip(1.e-5,.99999)/(1-u['ordinal'][mask]).clip(1e-5))]
    data={};save={}
    for task,y in [('any',obs['added']>0),('agree',obs['added']>=2),('end',obs['tail'].sum(1)>0),('severe',obs['severe'])]:
        info={}
        models=[('base',word),('add',np.c_[word,evidence])]
        if task=='severe':models+=[('net',None),('netbase',np.c_[neural,word]),('netadd',np.c_[neural,word,evidence])]
        for name,x in models:
            q=u['ordinal'][mask][:,1] if x is None else learn(x,fold,y)
            save[task+'_'+name]=q
            v=scores_of(y,q,round(.06*len(y)))
            hit=np.zeros(len(y),bool)
            hit[np.argsort(-q,kind='stable')[:v['budget']]]=True
            marked=hit&obs['severe']
            v.update(marked_insert=int(np.sum(marked&(obs['added']>0))),false_insert=int(np.sum(hit&~obs['severe']&(obs['added']>0))),
             false_perfect=int(np.sum(hit&obs['perfect'])),hit_by_fold=[int(np.sum(hit&y&(fold==k))) for k in range(5)])
            print(task,name,round(v['ap'],4),v['hits'],v['count'],'severe insert/FP/perfect',v['marked_insert'],v['false_insert'],v['false_perfect'],flush=True)
            info[name]=v
        data[task]=info
    (B/'probe30.json').write_text(json.dumps(data,allow_nan=False,indent=2),'utf8')
    np.savez(B/'probe30.npz',ids=a['ids'],**save)
if __name__=='__main__':main()
