"""What distinguishes genuinely missed critical words? Descriptive speaker-held-out training analysis."""
from corpus import *
from fit9 import combine,B
import sys,re
def cases():
    rows=[r for r in load_rows() if r['split']=='train']
    z=dict(np.load(OUT/'targets_train.npz'))
    assert np.array_equal(z['ids'],[r['id'] for r in rows])
    w=[word for r in rows for word in r['raw']['words']]
    gold=np.array([e['accuracy'] for e in w])
    assert np.array_equal(z['wf'],gold)
    mm=np.load(OUT/'restored_train.npz')
    n=z['nw'];len_p=mm['wlen'];t=mm['ph']
    loc=len_p.cumsum()-len_p
    insert=np.array([sum('[' in f for f in e['phones']) for e in w])
    stress=np.array([sum(q<10 for q in e['stress']) for e in w])
    syll=np.array([len(re.findall('[012]',e['ref-phones'])) for e in w])
    words=np.array([e['text'] for e in w])
    votes=(gold<4).sum(1)
    sever=votes>=3
    anycrit=np.add.reduceat(((t==0).sum(1)>=3).astype(int),loc)
    anyheavy=np.add.reduceat(((t==1).sum(1)>=3).astype(int),loc)
    allknown=np.minimum.reduceat((t>=0).all(1),loc)
    k=np.arange(len(votes))-np.repeat(n.cumsum()-n,n)
    last=np.repeat(n,n)-1-k
    count=np.add.reduceat(sever.astype(int),n.cumsum()-n)
    low=z['raters'][:,0].mean(1)<40
    near=np.repeat(low&(count<=2),n)
    sides={'any':np.ones(len(k),bool),'lowfew':near,'rest':~near,'start':k==0,'end':last==0,'inside':(k>0)&(last>0),'insertion':insert>=1,
           'unanimous':votes==5,'splitvote':(votes>=3)&(votes<=4),'stress':stress>=3,'short':len_p<=2,'long':len_p>=5,'multisyllable':syll>=2,
           'one_syllable':syll==1,'no_severe_phone':(anycrit==0)&allknown,'one_critical_phone':(anycrit==1)&allknown,
           'many_critical_phone':(anycrit>1)&allknown,'heavy':anyheavy>0,'uncertain_dictionary':~allknown,
           }
    counts=Counter(words)
    sides['shared_lexical']=np.array([counts[t]>10 for t in words])
    sides['rare']=np.array([counts[t]<=2 for t in words])
    return z,n,sever,sides,votes,words
def run(names):
    z,n,sever,sides,votes,words=cases()
    m=np.arange(20)[None,:]<n[:,None];total=round(.06*len(sever))
    for name in names:
        a=combine(name.split('_'))
        risk=a['ordinal'][m][:,1];pred=a['word'][m]
        flagged=np.zeros(len(sever),bool)
        flagged[np.argsort(-risk,kind='stable')[:total]]=True
        report={}
        for key,v in sides.items():
            hit=sever&v;bad=hit&~flagged
            stats=dict(all=int(v.sum()),marked=int(hit.sum()),missed=int(bad.sum()),false=int((flagged&v&~hit).sum()),
              pct_missed=round(100*bad.sum()/max(1,hit.sum()),1),severity_score=float(pred[hit].mean()) if hit.any() else None)
            report[key]=stats
            if key in ('any','lowfew','start','end','inside','unanimous','splitvote','short','long','multisyllable','rare','shared_lexical','one_critical_phone','many_critical_phone','insertion','uncertain_dictionary'):
                print(name,key,stats['missed'],'of',stats['marked'],stats['pct_missed'],'FP',stats['false'])
        (B/(name+'_miss29.json')).write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run(sys.argv[1:])
