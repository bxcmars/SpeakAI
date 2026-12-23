"""Replay integration logic from two independently cached complete waveform runs."""
from corpus import *
from validation import metrics
import sys
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
from reading import compare
def records(path):return [json.loads(l) for l in (OUT/path).read_text(encoding='utf8').splitlines()]
def cached():
    rs=[r for r in load_rows() if r['part']=='test']
    wr={q['id']:q for q in records('wave_test_cuda_v4.jsonl')}
    asr={q['id']:q for q in records('asr_para_test.jsonl')}
    assert set(wr)==set(asr)=={r['id'] for r in rs} and len(rs)==2500
    blocks=[]
    for row in rs:
        k=row['id'];h=asr[k];s=wr[k]
        assert s['official_score'] is None and (s['research_score'] is None)==bool(s['reason'])
        assert abs(h['duration']-s['audio']['seconds'])<.001
        assert sha(DATA/row['wav'])==h['sha']
        blocks.append(s['reason'] or compare(row['reference'],h['words'],h['duration'])['block'])
    return rs,wr,blocks
def run():
    rs,wr,blocks=cached()
    prior=json.loads((OUT/'cal3.json').read_text('utf8'))['train_mean']
    y=np.array([r['y'][0] for r in rs],float)
    sp=np.array([r['speaker'] for r in rs])
    p=np.array([wr[r['id']]['research_score'] for r in rs],float)
    raw=np.load(OUT/'selected3.npz')['p']
    out={}
    for label,z in [('raw',raw),('acoustic',p),('with_reading_check',np.where(np.array(blocks,dtype=object)==None,p,np.nan))]:
        v=metrics(y,z,sp,prior)
        print(label,summary({k:v[k] for k in ['n','MAE','PCC','worst','improvement']}),summary({k:v['under40'][k] for k in ['n','signed_mean','positive_mean']}))
        out[label]=v
    for band,mask in [('all',np.ones(len(y),bool)),('under40',y<40),('under20',y<20)]:
        out['reasons_'+band]=Counter(str(k) for k,m in zip(blocks,mask) if m)
        print(band,out['reasons_'+band])
    d={(r['id'],r['case']):r for r in records('stress_test_v4.jsonl')}
    partial=records('asr_halves.jsonl')
    for case in ['half_tail_muted','half_no_padding']:
        group=[z for z in partial if z['case']==case]
        assert len(group)==125
        a=[compare(q['ref'],q['words'],q['sec'])['block'] for q in group]
        c=Counter(str(v) for v in a)
        if case=='half_tail_muted':
            c['integrated_accepted']=sum(v is None and d[(q['id'],case)]['research_score'] is not None for q,v in zip(group,a))
        out[case]=c
        print(case,c)
    (OUT/'compare_v4.json').write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':run()
