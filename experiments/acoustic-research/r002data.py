from pathlib import Path
import sys,json
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
import numpy as np
from experiments.pronunciation import pronunciada_score_validation as v
out=Path(__file__).parent
p=root/'local/data/pronunciation/speechocean762-manifest.json'
base=root/'local/reports/pronunciada'
a='overall'
data=v._partition(json.loads(p.read_text(encoding='utf-8-sig'))['recordings'],*[v._cache(base/(name+'-fp16.jsonl'),s,v._hash(p))[0] for name,s in [('train','train'),('final','test')]])
sets=[]
for k,raw in data.items():
    rows,exc=v._eligible(raw,a)
    if k=='fit':
        methods,(lo,hi)=v._fit(rows,a)
        m=methods['monotone_affine']
        print(m,lo,hi,rows[0]['audio_quality'],ascii(rows[0]['phones'])[:320])
    r=[z for z in rows if lo<=z['predictions'][a]<=hi]
    sets.append(r)
    print(k,len(r),exc,len(rows)-len(r),v._label_gate(r,a,1,1))
