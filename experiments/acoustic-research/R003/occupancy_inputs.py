"""Acoustic evidence for absent reference spans via held-out words.
Missing spans are known by construction. They are never human grades.
No model receives a transcript decoded by a text recognizer."""
from pairs import word_data,ref,words
from corpus import *
from collections import defaultdict
def insert(k,rows,by,phase):
    src=rows[k];ws=words(src['reference'])
    rng=np.random.default_rng(int(hashlib.sha256((src['id']+'-omission-'+str(phase)).encode()).hexdigest()[:10],16))
    # Sample reference spans only from the SAME speaker's other training prompts.
    options=by[src['speaker']]
    spans=[]
    for a in options:
        if a==k:continue
        other=words(rows[a]['reference'])
        for n in range(1,min(len(other),5)+1):
            for j in range(len(other)-n+1):
                sub=other[j:j+n]
                if not set(sub)&set(ws):spans.append(sub)
    if not spans:raise ValueError('No disjoint text')
    sub=spans[int(rng.integers(len(spans)))]
    if phase==0 or len(ws)<2:i=0 if int(rng.integers(2)) else len(ws)
    else:i=int(rng.integers(1,len(ws)))
    pieces=ws[:i]+sub+ws[i:]
    absent=np.r_[np.zeros(i),np.ones(len(sub)),np.zeros(len(ws)-i)]
    return ' '.join(pieces),absent
def run():
    rows=[q for q in load_rows() if q['split']=='train']
    by=defaultdict(list)
    for i,r in enumerate(rows):by[r['speaker']].append(i)
    assert len(by)==125 and len(rows)==2500
    out=[];start=time.perf_counter()
    for i,r in enumerate(rows):
        with np.load(OUT/'neutral'/(r['id']+'.npz')) as z:q=z['logits']
        for phase in [0,1]:
            text,absent=insert(i,rows,by,phase)
            assert not ref(text)[2]
            w=word_data(q,text)
            assert len(w)==len(absent) and np.isfinite(w).all()
            out.append((w,absent))
        if (i+1)%500==0:print(i+1,round(time.perf_counter()-start,2),flush=True)
    w,absent=zip(*out)
    path=OUT/'occupancy_train.npz'
    np.savez(path,x=np.vstack(w),missing=np.concatenate(absent),n=[len(j) for j in w],ids=np.repeat([r['id'] for r in rows],2))
    print(len(np.concatenate(absent)),int(np.concatenate(absent).sum()),sha(path))
if __name__=='__main__':run()
