"""Compare error types while retaining every original low-grade recording.
All groups based on labels are for this offline report only."""
from corpus import OUT,np,load_rows,json,sha
from validation import summarize
from probe_report import age_map
import sys
B=OUT/'model9'
def metadata():
    rows=[r for r in load_rows() if r['part']=='test']
    book=dict(np.load(OUT/'selected9.npz'))
    y=book['y'];s=book['sp'];ids=book['ids']
    assert [r['id'] for r in rows]==list(ids)
    records=[json.loads(q) for q in (OUT/'release_runtime9_low_cuda.jsonl').read_text('utf8').splitlines()]
    low=y<40
    valid=np.zeros(len(y),bool)
    valid[low]=[z['research_score'] is not None for z in records]
    assert [z['id'] for z in records]==list(ids[low])
    c=np.array([sum(sum(v<4 for v in w['accuracy'])>=3 for w in r['raw']['words']) for r in rows])
    m=np.array([r['y'][4] for r in rows])
    age=age_map()
    minor=np.array([age[t]<18 for t in s])
    return book,dict(all=low,adult=low&~minor,minor=low&minor,normal=low&(book['vad']>=.24),
        complete=low&(m>=95),few=low&(c<=2),one=low&(c<2),two=low&(c==2),many=low&(c>=3),
        lt20=y<20,mid=(y>=40)&(y<60),mid_many=(y>=40)&(y<60)&(c>=3)),valid
def ci(y,s,test,reference,low):
    # Paired speaker-cluster interval for positive-part bias differences.
    diff=(test-y).clip(0)-(reference-y).clip(0)
    a=np.array([[diff[low&(s==q)].sum(),sum(low&(s==q))] for q in np.unique(s[low])])
    rng=np.random.default_rng(22313)
    mix=a[rng.integers(len(a),size=(6000,len(a)))].sum(1)
    return np.percentile(mix[:,0]/mix[:,1],[2.5,50,97.5]).tolist()
def compute(names):
    base,groups,valid=metadata()
    y=base['y'];s=base['sp']
    all_info={}
    for name in names:
        path=B/(name+'_pred.npz')
        z=np.load(path)
        assert np.array_equal(z['ids'],base['ids']) and np.array_equal(z['y'],y)
        p=z['fixed'];returned=np.where(valid,p,np.nan)
        info={}
        for k,m in groups.items():
            entry={t:summarize(y,v,s,m) for t,v in [('raw',z['fixed_before']),('all',p),('fixed_v9_low_mask',returned)]}
            entry['vs_base95']=ci(y,s,p,base['p'],m)
            entry['over15']=int(((p-y)[m]>15).sum())
            info[k]=entry
        print(name,'over all / full / few / two / many / V9mask / two mask / signed mid many',*[round(v,3) for v in
              [*[info[k]['all']['positive_mean'] for k in ['all','complete','few','two','many']],
               *[info[k]['fixed_v9_low_mask']['positive_mean'] for k in ['all','two']],info['mid_many']['all']['signed_mean']]],flush=True)
        all_info[name]=dict(groups=info,source=sha(path),note='Fixed V9 mask is applied to cached low grades, not an end-to-end score.')
    dest=B/('tail23_'+'-'.join(names)+'.json')
    dest.write_text(json.dumps(all_info,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':compute(sys.argv[1:])
