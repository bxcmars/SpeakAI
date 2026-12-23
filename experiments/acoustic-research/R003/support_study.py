"""Technical content checks. No pronunciation labels used to fit, choose thresholds, or set this gate."""
from match import *
import sys
sys.path.insert(0,str(OUT/'runtime5'))
from reading import compare
from sklearn.ensemble import ExtraTreesClassifier
def read_part(part):
    fragments=[json.loads(x) for x in (OUT/f'proof_audio_{part}.jsonl').read_text('utf8').splitlines()]
    g=np.load(OUT/('pairs_'+part+'.npz'))
    assert not set(f['id'] for f in fragments)-set(g['ids'])
    keep=[t for t in fragments if not t['bad']]
    frag=np.array([t['features'] for t in keep])
    obs=[fields(g),fields(g,True),frag]
    if part=='fit':return obs
    script={r['id']:r['reference'] for r in load_rows() if r['part']==part}
    para={r['id']:r for r in map(json.loads,(OUT/f'asr_para_{part}.jsonl').read_text('utf8').splitlines())}
    assert set(g['ids'])==set(para)==set(script)
    def checked(alt):
        t=[]
        for i,k in enumerate(g['ids']):
            z=para[k]
            text=script[g['ids'][g['alt'][i]]] if alt else script[k]
            t.append(compare(text,z['words'],z['duration'])['block'])
        return t
    blocks=[checked(False),checked(True),[f['check'] for f in keep]]
    def encode(group):
        mapping=[None,'reading_needs_reference_check','possible_incomplete_reading','no_spoken_words']
        return np.array([mapping.index(z) for z in group])
    return obs,[encode(v) for v in blocks]
def trees(weight):
    obs=read_part('fit')
    x=np.concatenate(obs)
    y=np.repeat([1,0,0],[len(a) for a in obs])
    weights=np.concatenate([np.full(len(a),b) for a,b in zip(obs,[1.,1.,weight])])
    model=ExtraTreesClassifier(n_estimators=200,max_depth=15,min_samples_leaf=2,max_features=.35,random_state=371,n_jobs=1)
    model.fit(x,y,sample_weight=weights)
    f=[];th=[];left=[];right=[];roots=[];pr=[]
    for estimator in model.estimators_:
        tree=estimator.tree_
        k=len(f)
        roots.append(k)
        f.extend(tree.feature.clip(0));th.extend(tree.threshold)
        left.extend(np.where(tree.children_left<0,np.arange(tree.node_count),tree.children_left)+k)
        right.extend(np.where(tree.children_right<0,np.arange(tree.node_count),tree.children_right)+k)
        pr.extend(tree.value[:,0,1]/tree.value[:,0].sum(1))
    table=dict(features=np.array(f),thresholds=np.array(th),left=np.array(left),right=np.array(right),roots=np.array(roots),p=np.array(pr),depth=15)
    assert np.allclose(run_export(table,x),model.predict_proba(x)[:,1])
    return table
def decisions(q,c,cut):
    thresholds=np.asarray(cut)
    return q>=thresholds[c]
def evaluate(decs):
    return tuple(int(z.sum()) for z in decs)
def signals(t,rows):
    xx,blocks=rows
    return [run_export(t,x) for x in xx],blocks
def assess(out,cut):
    scores,blocks=out
    return [decisions(q,c,cut) for q,c in zip(scores,blocks)]
def compare_cuts(scores):
    p,c=scores
    allowed=[]
    # Quantity of accepted recordings for each of three ASR conditions.
    for code in range(3):
        table={}
        for t in np.r_[np.arange(3,101)/100,1.1]:
            stats=tuple(int(((k==code)&(q>=t)).sum()) for k,q in zip(c,p))
            if stats[1]<=2 and stats[2]<=2:table[stats]=float(t)
        allowed.append([(s,t) for s,t in table.items()])
    from itertools import product
    for combo in product(*allowed):
        q=np.sum([r[0] for r in combo],0)
        cut=[r[1] for r in combo]+[1.1]
        if cut[1]>=cut[0] and cut[2]>=cut[0] and q[1]<=2 and q[2]<=2:
            yield dict(retain=int(q[0]),swap=int(q[1]),halves=int(q[2]),cut=cut)
def quality(v):
    return (v['retain']-4*v['swap']-3*v['halves'],v['retain'],-sum(v['cut'][:3]))
def study():
    rows=read_part('dev')
    old=dict(np.load(OUT/'match.npz'))
    q=signals(old,rows)
    print('dev base',evaluate(assess(q,[float(old['cut']),1.1,1.1,1.1])),flush=True)
    best=None
    for weight in [.6,1.5,3.]:
        t=trees(weight)
        s=signals(t,rows)
        v=max(compare_cuts(s),key=quality)
        print('dev',weight,v,flush=True)
        if best is None or quality(v)>quality(best[0]):best=(v,t,weight)
    choice,t,weight=best
    path=OUT/'support_trial.npz'
    if path.exists():raise ValueError('Frozen model already exists')
    np.savez_compressed(path,**t,cuts=choice['cut'],weight=weight)
    print(sha(path),flush=True)
def test():
    old=dict(np.load(OUT/'match.npz'))
    t=dict(np.load(OUT/'support_trial.npz'))
    for part in ['dev','test']:
        rows=read_part(part)
        a=assess(signals(old,rows),[float(old['cut']),1.1,1.1,1.1])
        b=assess(signals(t,rows),t['cuts'])
        print(part,[len(x) for x in a],evaluate(a),evaluate(b),'restored',int((b[0]&~a[0]).sum()),'newly_blocked',int((a[0]&~b[0]).sum()))
if __name__=='__main__':study() if sys.argv[1]=='fit' else test()
