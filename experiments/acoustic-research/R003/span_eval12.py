from optional_fit9 import *
import sys
def details(d,p,truth=None):
    q=np.maximum(p[0],(p[1]-.6)/.4)
    flagged=q>.5
    if truth is None:
        nw=d['lengths']
        n=np.add.reduceat(d['rates'],nw.cumsum()-nw)
        masks={'inside':np.arange(len(n))%2==1,'edge':np.arange(len(n))%2==0,
            'one':n==1,'many':n>1}
        truth=d['rates'].astype(bool)
        parts={k:np.repeat(mask,nw) for k,mask in masks.items()}
        pieces=[(k,ix,truth) for k,ix in parts.items()]
    else:
        pieces=[('zero',np.ones(len(q),bool),(truth==0).sum(1)>=3),('under2',np.ones(len(q),bool),(truth<2).sum(1)>=3)]
        severe=(truth<4).sum(1)>=3
        clean=(truth==10).sum(1)>=4
        pieces.extend([('severe_but_atleast2',severe&((truth<2).sum(1)<3),np.zeros(len(q),bool)),('clean',clean,np.zeros(len(q),bool))])
    return {k:dict(n=int(ix.sum()),n_miss=int(sum(ix&target)),hits=int(sum(ix&target&flagged)),false=int(sum(ix&~target&flagged)),
         AP=float(average_precision_score(target[ix],q[ix])) if np.any(target[ix]) else None) for k,ix,target in pieces}
def run(part):
    real=original(part)
    truth=np.load(OUT/f'targets_{part}.npz')['wf']
    report={}
    if part=='train':
        old=np.load(B/'optional_oof.npz')
        new=np.load(B/'span12_oof.npz')
        assert np.array_equal(new['fold'][:2500],np.load(OUT/'cleanfolds/oof0.npz')['fold'])
        work=[('real',real,old['real'],new['real']),('aug',ref_data(),old['aug'],new['aug'])]
    elif part=='test':
        assert json.loads((B/'span12_train_stats.json').read_text('utf8'))['advance']
        old=np.load(B/'optional_score_test.npz')
        new=np.load(B/'span12_test.npz')
        assert np.array_equal(new['ids'],real['ids'])
        work=[('real',real,np.stack([old['low'],old['p']]),new['p'])]
    else:raise ValueError(part)
    for key,d,x,y in work:
        z=np.stack([x[0],y[:,0]])
        assert z.shape==x.shape
        report[key]=[]
        for prefix,p in [('baseline',x),('span',z)]:
            stats=score(prefix+' '+key,d,p)
            stats['cases']=details(d,p,truth if key=='real' else None)
            report[key].append(stats)
            print('  ',prefix,[(k,s['hits'],s['false']) for k,s in stats['cases'].items()])
    if part=='train':
        a,b=report['real'];u,v=report['aug']
        report['advance']=bool(b['mae']<=a['mae']+.01 and b['false_gap']<=a['false_gap'] and v['mae']<u['mae'])
        print('advance',report['advance'])
    (B/f'span12_{part}_stats.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run(sys.argv[1])
