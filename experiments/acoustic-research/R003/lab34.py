"""Regression checks with previously seen data only. Do not assign human scores."""
from article_engine34 import *
from run_chain import full_rows,deployment
from collections import Counter
D=HERE/'passage34';D.mkdir(exist_ok=True)
def validate(r):
    assert r['whole_score'] is r['research_score'] is r['official_score'] is None
    assert r['scope']=='whole_reading'
    for z in r['segments']+r['sentences']:
        assert z['official_score'] is None
    if 'audio' not in r:return
    limit=r['audio']['seconds']+.0002
    def walk(p):
        if isinstance(p,dict):
            for k,v in p.items():
                if k in ('replay_seconds','source_range_seconds','quiet_range_seconds','range_seconds','source_seconds','core_seconds') and v is not None:
                    assert 0<=v[0]<v[1]<=limit,(limit,k,v)
                walk(v)
        if isinstance(p,(list,tuple)):
            for v in p:walk(v)
    walk(r)
    if 'content' not in r:return
    c=r['content']['counts'];assert c['reference']==c['omitted']+c['matched']+c['substituted']
    assert c['observed']==c['added']+c['matched']+c['substituted']
    if 'overview' not in r:return
    use=[w['index'] for f in r['segments'] for w in f['word_evidence']]
    assert len(use)==len(set(use))==r['overview']['acoustic_words']
    assert all(r['content']['links'][i]['mode']!='omitted' for i in use)
    assert all(s['research_score'] is None for s in r['sentences'])
    for f in r['segments']:
        if f['research_score'] is not None:
            assert 0<=f['research_score']<=100 and f['reason'] is None and 3<=f['stop']-f['first']<=10
def atomic(path,r):
    temp=path.with_suffix('.partial.json')
    temp.write_text(json.dumps(r,indent=1,ensure_ascii=False,allow_nan=False),'utf8')
    temp.replace(path)
def run(engine,group):
    rows={}
    for k,p,t,flag in full_rows(group):
        if group=='local' and k not in [f'R0{i}' for i in range(1,7)]:continue
        r=engine.read(p,t);validate(r)
        o=r.get('overview',{})
        print(group,k,r['state'],r['reason'],o.get('acoustic_words','—'),o.get('events','—'),[s['reason'] or s['research_score'] for s in r['segments']],flush=True)
        if group=='local':
            orig=json.loads(p.with_name('metrics.json').read_text('utf-8-sig'))['cases'][k]
            assert orig['pcm']['sha256']==r['wave_sha256']
            r['intended_spoken_words']=orig['expected_spoken_words']
        rows[k]=r
    atomic(D/f'{group}_{engine.device}.json',rows)
if __name__=='__main__':
    assert deployment(HERE/'runtime9')=='2210b0ca9bb533bd8782f5710c0da05fd8703ab52fea3a2d1776c7e5f0b2efbf'
    engine=Reader('cuda')
    for group in sys.argv[1:]:run(engine,group)
    print('peak MiB',round(torch.cuda.max_memory_allocated()/2**20))
