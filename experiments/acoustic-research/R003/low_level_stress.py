"""Playback level changes: no human ratings. Reduce volume of real speech and invalid inputs by the same amounts."""
from stress import *
def validation(label,part):
    sys.addaudithook(policy)
    model=Scorer('cuda')
    out=OUT/f'level_stress_{part}_{label}.jsonl'
    old=[json.loads(l) for l in out.read_text('utf8').splitlines()] if out.exists() else []
    assert all(r['model']==VERSION for r in old)
    seen={(z['id'],z['case']) for z in old}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp,out.open('a',encoding='utf8') as f:
        p=Path(tmp)/'off.wav'
        for ix,r in enumerate(choose(part,2 if part=='dev' else 1),1):
            for name,x in cases(r):
                if name not in ('original','silence','noise_like_speech','steady_tone','tonal_like_speech','backwards','clip'):continue
                for delta in ([0,12,24,40] if name=='original' else [24]):
                    cat=name+('_-'+str(delta) if delta else '')
                    if (r['id'],cat) in seen:continue
                    # Clip in PCM before gain, to retain distortion.
                    z=np.clip(np.rint(x*32768),-32768,32767)/32768
                    save(p,z*10**(-delta/20))
                    report=model.score(p,r['reference'])
                    assert report['official_score'] is None
                    rec=dict(id=r['id'],case=cat,**report)
                    old.append(rec)
                    print(json.dumps(rec,allow_nan=False),file=f,flush=True)
            if ix%20==0:print(ix,flush=True)
    summarize(old)
if __name__=='__main__':validation(*sys.argv[1:])

