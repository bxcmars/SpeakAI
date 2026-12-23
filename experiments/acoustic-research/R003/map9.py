"""Recover only phone IDs common to every least-edit alignment of two published word dictionaries.
No transcript or label enters feature computation. Keep dictionary disagreements unlabeled.
"""
from corpus import *
import re,sys,functools
def parse_labels(raw):
    return [(re.sub('[^A-Za-z]','',x).upper(),0 if x.startswith('(') else 1 if x.startswith('{') else 2)
        for x in raw.split() if not x.startswith('[')]
def trusted_pairs(a,b):
    if a==b:return list(enumerate(range(len(a))))
    @functools.lru_cache(None)
    def solve(i,j):
        if not i or not j:return i+j,frozenset()
        cost,used=solve(i-1,j-1)
        equal=a[i-1]==b[j-1]
        d,s=solve(i-1,j)
        e,t=solve(i,j-1)
        choices=[(cost+int(not equal),used|{(i-1,j-1)} if equal else used),(d+1,s),(e+1,t)]
        best=min(k for k,v in choices)
        return best,frozenset.intersection(*(v for k,v in choices if k==best))
    return sorted(solve(len(a),len(b))[1])
def build(part):
    assert part in ['test','train']
    first=np.load(OUT/f'targets_{part}.npz')
    old=first['ph']
    new=old.copy()
    ids=first['ids']
    names={v:k for k,v in json.loads((OUT/'external/hubert-base-phoneme-en/vocab.json').read_text('utf8')).items()}
    rows=[r for r in load_rows() if (r['part']=='test')==(part=='test')]
    assert [r['id'] for r in rows]==ids.tolist()
    offset=0;updates=Counter();src=[];wseq=[];original_refs=[]
    for i,r in enumerate(rows):
        with np.load(OUT/'neutral'/(r['id']+'.npz')) as z:
            tar=z['tar'];wi=z['wi']
        assert np.array_equal(first['tar'][offset:offset+len(tar)],tar)
        for j,w in enumerate(r['raw']['words']):
            l=np.flatnonzero(wi==j)
            wanted=[names[v] for v in tar[l]]
            given=[t for t,_ in parse_labels(w['ref-phones'])]
            pairs=trusted_pairs(wanted,given)
            src.append(len(l));wseq.extend([j]*len(l));original_refs.append(int(wanted==given))
            for v,ref in enumerate(w['phones']):
                annotated=parse_labels(ref)
                if [k for k,_ in annotated]!=given:continue
                for u,t in pairs:
                    ix=offset+l[u]
                    score=annotated[t][1]
                    assert old[ix,v] in (-1,score)
                    if old[ix,v]<0:updates[score]+=1
                    new[ix,v]=score
        offset+=len(tar)
    assert offset==len(new)==len(wseq)
    assert np.array_equal(old[old>=0],new[old>=0])
    dest=OUT/f'restored_{part}.npz'
    fields=dict(ids=ids,wi=np.array(wseq,dtype=np.int32),wlen=src,original_refs=original_refs,ph=new)
    if not dest.is_file():np.savez(dest,**fields)
    else:
        with np.load(dest) as state:
            for k,v in fields.items():assert np.array_equal(v,state[k])
    print(part,'full labels',int((old>=0).all(1).sum()),int((new>=0).all(1).sum()),'unlabeled',int((new<0).all(1).sum()),'new individual votes',dict(updates),'sha',sha(dest),flush=True)
if __name__=='__main__':
    for x in sys.argv[1:]:build(x)
