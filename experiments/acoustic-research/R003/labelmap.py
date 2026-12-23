"""Independent target builder. Matching the five labels to prompt slots affects supervision only."""
from corpus import *
from align import ref,V,words
import re
def tokens(raw):
    vals=[]
    for item in raw.split():
        if item.startswith('['):continue
        name=re.sub(r'[^A-Za-z]','',item).upper()
        grade=1 if item.startswith('{') else 0 if item.startswith('(') else 2
        vals.append((name,grade))
    return vals
def phone_truth(r):
    tar,wi,miss=ref(r['reference'])
    assert not miss
    assert len(r['raw']['words'])==len(words(r['reference']))
    labels=np.full((len(tar),5),-1,dtype=np.int8)
    for j,w in enumerate(r['raw']['words']):
        phones=tokens(w['ref-phones'])
        ids=[V.get(g,-1) for g,_ in phones]
        mask=wi==j
        if tar[mask].tolist()!=ids:continue
        for i,raw in enumerate(w['phones']):
            annotations=tokens(raw)
            if [k[0] for k in phones]!=[k[0] for k in annotations]:continue
            labels[mask,i]=[g for _,g in annotations]
    return tar,labels
def build(part):
    g=[r for r in load_rows() if (r['part']=='test')==(part=='test')]
    tar,phones=zip(*[phone_truth(r) for r in g])
    n=[len(t) for t in tar]
    ph=np.concatenate(phones,axis=0)
    counts=Counter(ph.flatten().tolist())
    ratings=np.array([r['raters'] for r in g])
    wf=np.concatenate([np.array([w['accuracy'] for w in r['raw']['words']]) for r in g])
    nw=[len(r['raw']['words']) for r in g]
    print(part,'phone slots',len(ph),'full',np.sum((ph>=0).all(1)),'labels',counts,'word consensus<6',np.sum(np.sum(wf<6,1)>=3),'of',len(wf),
        'individual<2',np.sum(wf<2),'of',wf.size)
    np.savez(OUT/('targets_'+part+'.npz'),ids=[q['id'] for q in g],n=n,nw=nw,tar=np.concatenate(tar),ph=ph,raters=ratings,wf=wf)
if __name__=='__main__':
    for p in ('train','test'):build(p)
