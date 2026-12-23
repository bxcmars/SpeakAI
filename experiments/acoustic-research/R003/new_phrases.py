"""Separate repeat check. Freeze longest matches >=4, remove known prompts and do not reuse WAVs."""
import fetch_repeats as src
from fetch_arctic import *
from collections import defaultdict,Counter
from itertools import combinations
from paired_segments import select
import paired_segments
ROOT2=DIR/'paired-new'
src.R=ROOT2
paired_segments.D=ROOT2
def freeze(p,d):
    if not p.exists():p.write_bytes(d)
    assert p.read_bytes()==d
def choose():
    get_sources()
    old=json.loads((DIR/'paired-phrases/plan.json').read_text('utf8'))
    omit={p for t in old['groups'] for p in t['ids']}
    pairs=defaultdict(list);log={}
    for k,t in re.findall(r'\(\s*(arctic_[ab]\d{4})\s+"(.*)"\s*\)',(DIR/'PROMPTS').read_text('utf8')):
        if k in omit:continue
        line=norm(t);log[k]=line
        words=line.split()
        for i in range(len(words)):
            for j in range(i+4,len(words)+1):pairs[' '.join(words[i:j])].append(k)
    found=sorted({(-len(t.split()),a,b,t) for t,ids in pairs.items() for a,b in combinations(sorted(set(ids)),2)})
    groups=[];seen=set()
    for n,a,b,t in found:
        if a in seen or b in seen:continue
        seen.update([a,b])
        groups.append(dict(key='new'+str(1+len(groups)),ids=[a,b],target=t,full=[log[a],log[b]]))
    ROOT2.mkdir(exist_ok=True)
    freeze(ROOT2/'plan.json',json.dumps(dict(revision=REVISION,exclusion='prior six recordings, no repeated prompt, longest first, then prompt IDs',minimum_tokens=4,groups=groups,people=sorted(INFO)),indent=2).encode())
    print(len(groups),[r['target'] for r in groups],sha(ROOT2/'plan.json'),flush=True)
    return groups
def main():
    gs=choose()
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=[r for item in pool.map(lambda s:src.fetch(s,gs),sorted(INFO)) for r in item]
    assert len(rows)==len(gs)*48 and all(len(z)==2 for z in [g['ids'] for g in gs])
    freeze(ROOT2/'records.json',json.dumps(rows,indent=1).encode())
    assert len([q for q in rows if q.get('wav_sha')])==len({q['wav_sha'] for q in rows if q.get('wav_sha')})
    for r in rows:r.update(select(r))
    p=ROOT2/'excerpts.json'
    freeze(p,json.dumps(rows,indent=2).encode('utf8'))
    print(len(rows),sha(p),Counter(r.get('skip','ready') for r in rows),np.percentile([r['duration'] for r in rows if not r.get('skip')],[0,50,100]),flush=True)
if __name__=='__main__':main()
