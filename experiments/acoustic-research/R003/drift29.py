"""Exact decomposition of score differences on fixed real phrases. No fitting on these items."""
from audit9 import *
from scale9 import basis,KNOTS
from collections import defaultdict
import sys
def terms(a,c,params):
    f,w,fl,pr,extra=np.asarray(a['pred'],float).T
    raw=.30*f+.70*(.008*w*c+.10*(fl+pr))
    basis0=basis(a,c)
    ww=np.array(params['weights'],float)
    j=len(KNOTS)-1
    base=basis0[:,:j]@ww[:j]
    detail=basis0[:,j+1:]*ww[j+1:]
    total=base+ww[j]+detail.sum(1)
    return raw,base,detail,total
def split(a,c,params,index):
    raw,base,detail,total=terms(a,c,params)
    l,r=index.T
    pred=a['pred']
    slope=(base[r]-base[l])/(raw[r]-raw[l]+1.e-11)
    res=(.0056*(pred[r,1]-pred[l,1])*(c[r]+c[l])*.5)
    x=np.column_stack([.30*(pred[r,0]-pred[l,0]),res,
        .0056*(pred[r,1]+pred[l,1])*.5*(c[r]-c[l]),
        .07*(pred[r,2]-pred[l,2]),.07*(pred[r,3]-pred[l,3])])*slope[:,None]
    addition=detail[r]-detail[l]
    z=np.c_[x,addition[:,:6].sum(1),addition[:,6:].sum(1)]
    diff=total[r]-total[l]
    assert np.allclose(z.sum(1),diff,atol=1.e-6)
    return diff,z,slope
def report(key):
    cfg=json.loads((B/(key+'_cal.json')).read_text('utf8'))
    a=combine(cfg['models'],'learn')
    ix={k:i for i,k in enumerate(a['ids'])}
    pairs=defaultdict(list)
    rec=[json.loads(row) for row in (OUT/'challenge18_learners_cuda.jsonl').read_text('utf8').splitlines()]
    for r in rec:
        if r['research_score'] is not None:pairs[r['actor'],r['statement']].append(ix[r['key']])
    ordered=[(k,m) for k,m in pairs.items() if len(m)==2]
    ids=np.array([m for _,m in ordered])
    assert len(ids)==68
    c,_,cap,_=evidence('learn')
    assert np.min(cap)>=np.max(c)-.0001
    diff,z,slope=split(a,c,cfg['params'],ids)
    score=np.load(B/(key+'_pred.npz'))['fixed_learn']
    assert np.allclose(diff,score[ids[:,1]]-score[ids[:,0]],atol=1.e-4)
    columns=['direct','accuracy','completeness','fluency','prosody','word_severity','joint_error']
    data=dict(terms=columns,records=[dict(phrase=m[0][1],delta=d,contributions=v.tolist()) for m,d,v in zip(ordered,diff,z)])
    for label,mask in [('all',np.ones(len(ids),bool)),('over8',abs(diff)>8),('near',abs(diff)<=3)]:
        q=np.sign(diff[mask])[:,None]*z[mask]
        if not len(q):continue
        data[label]=dict(n=len(q),absolute_mean=float(abs(diff[mask]).mean()),signed_component=q.mean(0).tolist(),
            magnitude=np.mean(abs(q),0).tolist(),fraction=(q.sum(0)/max(.01,abs(diff[mask]).sum())).tolist())
        print(key,label,len(q),round(float(abs(diff[mask]).mean()),3),q.mean(0).round(3),'mean slope',round(float(np.mean(slope[mask])),3))
    (B/f'drift29_{key}.json').write_text(json.dumps(data,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':
    for name in sys.argv[1:]:report(name)
