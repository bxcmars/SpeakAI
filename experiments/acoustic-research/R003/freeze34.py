"""Lock one article-engineering evaluation against two predeclared development subsets."""
from frames import *
from run_chain import deployment
D=OUT/'passage34'
def freeze():
    conf=json.loads((D/'full_dev2/config.json').read_text('utf8'))
    code={p.name:sha(p) for p in OUT.glob('article_*34.py')}
    assert conf['versions']==code
    assert sha(OUT/'cal9.json')=='6a1462e167a09c90802a3c25b58ea3d704ade1c3c2c53225b3483456f7681d00'
    assert deployment(OUT/'runtime9')==conf['runtime9']
    assert hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()=='dd440a5653b2437d4d44774014ed5c7913217a89136f53b41f0c6c475b629b6a'
    lock=dict(versions=code,release=conf['runtime9'],experiment='frozen34',stage='engineering_holdout_only',
        read_grades=False,hardware='RTX 4060 Laptop 8188 MiB',stability={'identity':.01,'queue':.1,'device':.5,
                'within_device_replay_endpoints':.02,'cross_device_replay_endpoints':.04,'same_input_passes':5},
        evaluation_scripts={s:sha(OUT/s) for s in ['suite34.py','lab34.py','measure34.py','corpus34.py']},
        data=conf['datasets'],sets={})
    for k,digest in lock['data'].items():
        p=D/(k+'.json');assert digest==sha(p)
        rows=json.loads(p.read_text('utf8'))
        a=[r for r in rows if r['group']=='train'];b=[r for r in rows if r['group']=='holdout']
        assert len(a)+len(b)==len(rows)
        assert len(b)==dict(natural=262,edited=96)[k]
        for key in ['speaker','key','sha']:
            assert not set(v[key] for v in a)&set(v[key] for v in b)
        assert all(r['labels'] is None for r in rows)
        for r in rows:assert sha(D/r['audio'])==r['sha']
        lock['sets'][k]=dict(development=len(a),holdout=len(b),held_ids=[v['key'] for v in b],
            speakers_or_file_proxies=len(set(v['speaker'] for v in b)),
            shared_paragraphs=len(set(v['text'] for v in a)&set(v['text'] for v in b)))
    file=D/'lock34.json'
    if file.exists():assert json.loads(file.read_text('utf8'))==lock
    else:
        assert not (D/'frozen34').exists()
        file.write_text(json.dumps(lock,indent=1),'utf8')
    print('locked',sha(file),'files',sum(v['holdout'] for v in lock['sets'].values()),flush=True)
if __name__=='__main__':freeze()
