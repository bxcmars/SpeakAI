"""Descriptive review without tuning. Report contributions for all lows, including withheld observations."""
from corpus import *
from validation import summarize
from probe_report import age_map
from release_report import ci_speaker
import sys
def report(v='8',device='cuda'):
    rows=[r for r in load_rows() if r['part']=='test']
    ids=[r['id'] for r in rows];sp=np.array([r['speaker'] for r in rows])
    age=age_map()
    minors=np.array([age[k]<18 for k in sp])
    y=np.stack([r['y'] for r in rows])
    c=y[:,4];y=y[:,0]
    low=y<40
    cfg=json.loads((OUT/f'cal{v}.json').read_text('utf8'))
    preds={}
    for j in dict.fromkeys(['5','6','7',v]):
        z=np.load(OUT/f'selected{j}.npz')
        assert list(z['ids'])==ids
        preds[j]=z['p']
    if 'before' in z:preds[v+'_no_cap']=z['before']
    path=OUT/f'release_runtime{v}_test_{device}.jsonl'
    if path.exists():
        real=[json.loads(l) for l in path.read_text('utf8').splitlines()]
        if len(real)==2500:
            assert [r['id'] for r in real]==ids
            book={r['id']:r for r in real}
            preds[v+'_returned']=np.array([r['research_score'] for r in real],float)
    info={}
    for label,p in preds.items():
        entry={}
        for name,m in [('low',low),('adult',low&~minors),('minor',low&minors),('very_low',y<20),('20to40',low&(y>=20)),
           ('coverage80',low&(c>=80)),('coverage80_minor',low&minors&(c>=80)),('below80',low&(c<80)),('40to60',(y>=40)&(y<60)),('60plus',y>=60)]:
            entry[name]=summarize(y,p,sp,m)
        entry['CI']=ci_speaker(y,p,sp,cfg['train_mean'])['positive_mean40']
        info[label]=entry
        print(label,'group n/all, over, signed, MAE',entry['CI'])
        print(' '.join(k+'='+str(x['n'])+'/'+str(x['all'])+' '+','.join(str(round(float(x[u]),2)) if x[u]!=None else '-' for u in ('positive_mean','signed_mean','MAE')) for k,x in list(entry.items())[:7]))
    dest=OUT/f'low_{v}.json'
    dest.write_text(json.dumps(info,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':report(*sys.argv[1:])
