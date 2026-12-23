"""Run a real model on every challenging control that qualified on ASR alone."""
import sys, json, wave, tempfile
from pathlib import Path
import numpy as np
from corpus import OUT,DATA,read,sha,load_rows
from coach18 import ContextCoach
from score import policy
from run_release import deployment
def run(device):
    sys.addaudithook(policy)
    results=[]
    net=ContextCoach(device)
    data={r['id']:r for r in load_rows() if r['part']=='test'}
    info=json.loads((OUT/'negative18.json').read_text('utf8'))
    records={(r['id'],r['case']):r for r in map(json.loads,(OUT/'proof_audio_test.jsonl').read_text().splitlines())}
    for r in info['halves']:
        if not r['ok']:continue
        k=r['id'];case=r['case'];real=data[k];p=DATA/real['wav'];x=read(p)
        cut=records[k,'tail_cut']['n']
        path=p;lo=None;hi=None
        with tempfile.TemporaryDirectory(dir=OUT,prefix='contrast18_') as tmp:
            if case=='tail_mute':
                path=Path(tmp)/'muted.wav'
                with wave.open(str(p),'rb') as f:
                    raw=f.readframes(f.getnframes());params=f.getparams()
                with wave.open(str(path),'wb') as f:
                    f.setparams(params);f.writeframes(raw[:cut*2]+bytes(len(raw)-cut*2))
            else:
                assert case in ('tail_cut','head_cut')
                lo,hi=((0.,cut/16000) if case=='tail_cut' else (cut/16000,len(x)/16000))
            z=net.score(path,real['reference'],lo,hi)
            assert z['official_score'] is None
            results.append(dict(id=k,case=case,out=z))
            print(k,case,z['reason'],z['research_score'],flush=True)
    trials=[json.loads(q) for q in (OUT/'release_runtime9_low_cuda.jsonl').read_text().splitlines()]
    for t in trials:
        if t['reason'] not in ('no_spoken_words','possible_incomplete_reading'):continue
        k=t['id'];r=data[k];p=DATA/r['wav'];assert sha(p)==t['wave_sha256']
        z=net.score(p,r['reference'])
        print(k,'under40',z['reason'],z['research_score'],flush=True)
        results.append(dict(id=k,case='under40',out=z))
    assert len(results)==9
    bad=[r['id'] for r in results if r['case']!='under40' and r['out']['research_score']!=None]
    (OUT/f'confirm18_{device}.json').write_text(json.dumps(dict(deployment=deployment(OUT/'runtime9'),
       cases=results,false_alarms=bad),indent=2,allow_nan=False),'utf8')
    assert not bad
if __name__=='__main__':run(sys.argv[1])
