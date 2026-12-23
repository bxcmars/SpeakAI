"""Prompt consistency detector with a threshold set only on development references."""
from corpus import *
def fields(p,negative=False):
    w=p['nw' if negative else 'w']
    n=p['negative_lengths' if negative else 'lengths']
    u=p['neg' if negative else 'ok']
    o=np.cumsum(n)-n
    return np.c_[u,np.add.reduceat(w,o,axis=0)/n[:,None],np.minimum.reduceat(w,o,axis=0),np.maximum.reduceat(w,o,axis=0)]
def one(stats,word):
    return np.r_[stats,word.mean(0),word.min(0),word.max(0)]
def run_export(table,x):
    # Evaluate only our own fitted binary tree tables, without pickling Python code.
    x=x.astype('float32')
    node=np.repeat(table['roots'][None,:],len(x),axis=0)
    for i in range(int(table['depth'])):
        test=x[np.arange(len(x))[:,None],table['features'][node]]<=table['thresholds'][node]
        node=np.where(test,table['left'][node],table['right'][node])
    return table['p'][node].mean(1)
def match_fit():
    from sklearn.ensemble import ExtraTreesClassifier
    fit=np.load(OUT/'pairs_fit.npz')
    dev=np.load(OUT/'pairs_dev.npz')
    x=np.vstack([fields(fit),fields(fit,True)])
    y=np.repeat([1,0],len(fit['ok']))
    classifier=ExtraTreesClassifier(n_estimators=160,max_depth=12,min_samples_leaf=4,max_features=.25,random_state=311,n_jobs=1)
    classifier.fit(x,y)
    f=[];th=[];left=[];right=[];roots=[];pr=[]
    for estimator in classifier.estimators_:
        tree=estimator.tree_
        k=len(f)
        roots.append(k)
        f.extend(tree.feature.clip(0));th.extend(tree.threshold)
        left.extend(np.where(tree.children_left<0,np.arange(tree.node_count),tree.children_left)+k)
        right.extend(np.where(tree.children_right<0,np.arange(tree.node_count),tree.children_right)+k)
        pr.extend(tree.value[:,0,1]/tree.value[:,0].sum(1))
    table=dict(features=np.array(f),thresholds=np.array(th),left=np.array(left),right=np.array(right),roots=np.array(roots),p=np.array(pr),depth=12)
    positive=run_export(table,fields(dev))
    assert np.allclose(positive,classifier.predict_proba(fields(dev))[:,1])
    # Allow at most 1% of original development references to be withheld for mismatch.
    table['cut']=np.sort(positive)[int(.01*len(positive))]
    np.savez_compressed(OUT/'match.npz',**table)
    print('fixed cut',table['cut'])
    for name in ['fit','dev','test']:
        group=np.load(OUT/('pairs_'+name+'.npz'))
        pos=run_export(table,fields(group));neg=run_export(table,fields(group,True))
        keep=pos>=table['cut'];reject=neg<table['cut']
        low=group['coverage']<80
        print(name,'original retained',keep.sum(),'/',len(pos),'unrelated rejected',reject.sum(),'/',len(neg),'low completeness deferred',sum(low&~keep),'/',sum(low))
        np.savez(OUT/('consistency_'+name+'.npz'),ids=group['ids'],pos=pos,neg=neg,keep=keep)
if __name__=='__main__':match_fit()
