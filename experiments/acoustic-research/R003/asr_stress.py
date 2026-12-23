"""Run only the reference checker, no artificial overall grades on controls."""
from corpus import *
from asr_models import build
import sys
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
from reading import compare
def parts(r):
    wav=read(DATA/r['wav'])
    with np.load(OUT/'neutral'/(r['id']+'.npz')) as z:
        wi=z['wi'];ix=z['ix']*320+200
    bounds=((ix[:-1]+ix[1:])//2)[wi[:-1]!=wi[1:]]
    middle=int(bounds[len(bounds)//2])
    short=wav[:middle]
    return {'half_tail_muted':np.r_[short,wav[middle:]*0],
            'half_no_padding':short.copy()}
def main():
    records=[json.loads(r) for r in (OUT/'stress_test_v4.jsonl').read_text('utf8').splitlines()]
    d={r['id']:r for r in records if r['case']=='half_tail_muted'}
    assert len(d)==125
    log=OUT/'asr_halves.jsonl'
    done=[json.loads(row) for row in log.read_text('utf8').splitlines()] if log.exists() else []
    seen={(z['id'],z['case']) for z in done}
    model=build('para')
    with log.open('a',encoding='utf8') as f:
        for r in load_rows():
            k=r['id']
            if k not in d:continue
            for name,x in parts(r).items():
                if (k,name) in seen:continue
                hypo=model(x)
                ref=r['reference']
                result=compare(ref,hypo['words'],len(x)/16000)
                rec=dict(id=k,ref=ref,case=name,sec=len(x)/16000,**hypo,**result)
                print(json.dumps(rec),file=f,flush=True)
                done.append(rec)
                if len(done)%50==0:print('progress',len(done),flush=True)
    for name in ['half_tail_muted','half_no_padding']:
        sub=[z for z in done if z['case']==name]
        print(name,len(sub),Counter(z['block'] for z in sub))
        if name=='half_tail_muted':
            both=[z['id'] for z in sub if not z['block'] and d[z['id']]['research_score'] is not None]
            print('both accepted',len(both),both)
if __name__=='__main__':main()
