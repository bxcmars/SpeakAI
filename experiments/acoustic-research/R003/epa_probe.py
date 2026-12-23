"""Out-of-domain check for EpaDB perceived nativeness. No use of its official test split."""
from frames import *
from epa_wav import normalized
from collections import Counter
import sys,re
from scipy.stats import spearmanr
DIR=OUT/'external/epadb'
def rows():
    base=DIR/'materials/train'
    speakers=sorted({p.parent.parent.name for p in base.glob('*/annotations_2/*.TextGrid')},key=lambda k:hashlib.sha256(('EpaDB_R003'+k).encode()).hexdigest())
    dev=set(speakers[:19])
    assert len(speakers)==29
    info=json.loads((OUT/'Independent-Review/assignment.json').read_text('utf8'))
    assert not set(speakers)&{v['speaker'] for v in info['rows']}
    for p in sorted(base.glob('*/annotations_2/*.TextGrid')):
        s=p.parent.parent.name
        k=p.stem
        text=(base/s/'transcriptions'/(k+'.lab')).read_text('utf-8-sig').strip()
        assert text.lower() not in {v['text'].lower() for v in info['rows']}
        yield dict(id=k,wav=base/s/'waveforms'/(k+'.wav'),speaker=s,prompt=k.split('_')[-1],text=text,
                 evaluation=s not in dev,pair=[p.parent.parent/'annotations_1'/p.name,p])
def read_rating(path):
    t=path.read_text('utf-8-sig')
    v=re.split(r'name\s*=\s*"\s*score\s*"',t,flags=re.I)
    assert len(v)==2,path
    y=re.findall(r'text\s*=\s*"\s*([1-5])/5\s*"',v[1].split('item [')[0])
    assert len(y)==1,path
    return int(y[0])
def evaluate(f=None):
    q=list(rows())
    r=np.array([[read_rating(x) for x in a['pair']] for a in q])
    s=np.array([a['speaker'] for a in q])
    y=r.mean(1)
    el=np.array([a['evaluation'] for a in q])
    def stats(a,b):
        if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:return dict(n=len(a),pearson=None,spearman=None)
        return dict(n=len(a),pearson=float(np.corrcoef(a,b)[0,1]),spearman=float(spearmanr(a,b).statistic))
    out=dict(target='EpaDB ordinal perceived nativeness 1 to 5, NOT the overall learning score')
    if f:
        data=[json.loads(z) for z in f.read_text('utf8').splitlines()]
        pred={z['id']:z for z in data}
        assert len(pred)==len(data)==len(q)==114
        score=np.array([pred[z['id']]['research_score'] for z in q],float)
        ok=np.isfinite(score)
        out['model']=data[0]['model']
        out['reasons']=dict(Counter(str(z['reason']) for z in data))
    for name,g in [('all',np.ones(len(q),bool)),('development',~el),('held_speakers',el)]:
        t=stats(*r[g].T)
        t.update(speakers=len(set(s[g])),mean_gap_levels=float(np.abs(r[g,0]-r[g,1]).mean()),
            gap_scaled_0_100_if_equidistant=float(np.abs(r[g,0]-r[g,1]).mean()*25),span_levels=float(np.ptp(y[g])))
        if f:
            u=g&ok
            t['against_average']=stats(score[u],y[u])
            people=sorted(set(s[u]))
            t['speaker_average']=stats(np.array([score[(s==p)&u].mean() for p in people]),np.array([y[(s==p)&u].mean() for p in people]))
            t['model_mean_by_human_grade']={str(level):round(float(score[u&(y==level)].mean()),3) for level in sorted(set(y[u]))}
        out[name]=t
        print(name,t['n'],t['speakers'],round(t['mean_gap_levels'],4),round(t['gap_scaled_0_100_if_equidistant'],2),t.get('against_average'))
    if f:
        f.with_suffix('.summary.json').write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
    return out
def run(label):
    sys.path.insert(0,str(OUT/'SpeakAI-Score'))
    from score import Scorer,policy
    sys.addaudithook(policy)
    model=Scorer('cuda')
    f=OUT/f'epa_{label}.jsonl'
    with f.open('w',encoding='utf8') as w:
        for r in rows():
            value=model.score(normalized(r['wav']),r['text'])
            assert value['official_score'] is None
            print(json.dumps(dict(id=r['id'],**value),allow_nan=False),file=w,flush=True)
    evaluate(f)
if __name__=='__main__':
    if sys.argv[1]=='ratings':evaluate()
    elif sys.argv[1]=='report':evaluate(OUT/f'epa_{sys.argv[2]}.jsonl')
    else:run(sys.argv[1])
