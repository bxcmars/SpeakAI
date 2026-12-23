"""Predeclared in-domain phonetic holdout. No synthetic omissions or overall ratings."""
from frames import *
from measure9 import scores_of
from events25 import paired_counts
from types15 import predict,make_inputs
from collections import Counter
B=OUT/'model9'
def check():
    f=B/'held27_all.npz'
    book=json.loads(f.with_suffix('.json').read_text('utf8'))
    assert sha(f)==book['sha']
    m=dict(np.load(f))
    assert len(book['rows'])==629
    old=dict(np.load(B/'held27_original.npz'))
    for k in ('ids','n','nw','person'):
        assert np.array_equal(old[k],m[k][m['original']])
    same=np.repeat(m['original'],m['n'])
    for k in ('num','tar','wi','zip','extra','votes'):assert np.array_equal(old[k],m[k][same])
    assert np.array_equal(old['margins'],m['margins'][np.repeat(m['original'],m['nw'])])
    assert len(m['ids'])==len(set(m['ids'])) and len(set(m['person']))==10
    sp=np.repeat(m['person'],m['n'])
    known=m['votes']>=0
    y=m['votes']
    features=make_inputs(m)
    preds={}
    for name,x in [('c0',features),('c12',np.column_stack([features,m['extra'][:,:12]]))]:
        src=B/f'events25_{name}.npz'
        assert sha(src)==book[name]
        p=predict(x,np.load(src))
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1.)
        preds[name]=p
    out=dict(source=book['sha'],c0=book['c0'],c12=book['c12'],allowed=629,
      excluded=Counter(r['skip'] for r in book['rows'] if r.get('skip')))
    for title,mask in [('combined',np.ones(len(y),bool)),('existing',same),('added',~same)]:
        people=np.unique(sp[mask])
        items=[r for r in book['rows'] if r['speaker'] in people and not r.get('skip')]
        report=dict(speakers=len(people),clips=len(items),prompts_shared=sum(r['shared_prompt_hash'] for r in items),
            targets=sum(r['nref'] for r in items),reference_phones=int(mask.sum()),known=int((known&mask).sum()),unknown=int((~known&mask).sum()))
        print(title,report,flush=True)
        for task,subset in [('omission',known),('substitution',known&(y!=2)),('any',known)]:
            z=mask&subset
            grade=(y[z]==2 if task=='omission' else y[z]>0)
            budget=round(.06*len(grade))
            def estimate(name):
                v=preds[name][z]
                return v[:,2] if task=='omission' else (v[:,1] if task=='substitution' else 1.-v[:,0])
            allinfo={}
            for name in preds:
                q=estimate(name)
                s=scores_of(grade,q,budget)
                s['at_half']=dict(hits=int(((q>=.5)&grade).sum()),reported=int((q>=.5).sum()),false=int(((q>=.5)&~grade).sum()))
                allinfo[name]=s
                print(title,task,name,round(s['ap'],4),'flag',budget,'hits',s['hits'],'of',s['count'],'p>=.5',s['at_half'],flush=True)
            allinfo['paired']=paired_counts(grade,estimate('c0'),estimate('c12'),sp[z],budget)
            report[task]=allinfo
        out[title]=report
    (B/'audit27.json').write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
    np.savez(B/'events27_holdout.npz',ids=m['ids'],n=m['n'],**preds)
if __name__=='__main__':check()
