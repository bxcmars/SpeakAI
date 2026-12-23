"""Test the auxiliary evidence alone. Full system requires additional independent acoustic support."""
from pathlib import Path
import json,sys,collections,numpy as np
from corpus import OUT,DATA,read,load_rows,sha
from context18 import qualified,statistics
from edges18 import framed
from new_real import material
from match import fields,run_export
sys.path.insert(0,str(OUT/'runtime9'))
from recognizer import Parakeet
from score import policy,controlled_gain
def run():
    sys.addaudithook(policy)
    target=OUT/'negative18.json'
    book=json.loads((OUT/'edges18.json').read_text('utf8'))
    x={item['key']:item['pad'] for item in book}
    actual=list(material());texts=sorted(set(t for m,p,t in actual))
    swapped=[];missing=[]
    for m,p,t in actual:
        if m['skip']:continue
        obs=x[m['key']]
        for text in texts:
            if t==text:continue
            if qualified(statistics(obs,text,m['seconds'])):swapped.append(m['key'])
        parts=t.split()
        for j in range(len(parts)+1):
            altered=' '.join(parts[:j]+['BEFORE','LUNCH']+parts[j:])
            if qualified(statistics(obs,altered,m['seconds'])):missing.append(m['key'])
    summary={'alternative_prompts':dict(total=len(book)*(len(texts)-1),admitted=len(swapped)),
             'two_absent_reference_words':dict(total=sum(r['orig']['n']+1 for r in book),admitted=len(missing))}
    print(summary,flush=True)
    full={r['id']:r for r in load_rows() if r['part']=='test'}
    asr=Parakeet(threads=2)
    diag=[];other=[]
    previous=[json.loads(l) for l in (OUT/'proof_audio_test.jsonl').read_text().splitlines()]
    assert len(previous)==375
    for j,record in enumerate(previous,1):
        key=record['id'];case=record['case']
        r=full[key]
        x=read(DATA/r['wav'])
        with np.load(OUT/'neutral'/(key+'.npz')) as q:
            wi=q['wi'];ix=q['ix']*320+200
        mids=((ix[1:]+ix[:-1])//2)[wi[1:]!=wi[:-1]]
        mid=int(mids[len(mids)//2])
        a={'tail_cut':x[:mid].copy(),'tail_mute':np.r_[x[:mid],x[mid:]*0.],'head_cut':x[mid:].copy()}[case]
        assert len(a)==record['n']
        obs=framed(asr,controlled_gain(a)[0])
        test=statistics(obs,r['reference'],len(a)/16000)
        diag.append(dict(id=key,case=case,ok=qualified(test),detail=test))
        if j%125==0:print('half',j,sum(v['ok'] for v in diag),flush=True)
    summary['truncated']=dict(total=len(previous),admitted=sum(v['ok'] for v in diag))
    test=dict(np.load(OUT/'pairs_test.npz'))
    param=dict(np.load(OUT/'runtime9/assets/support_trial.npz'))
    q=run_export(param,fields(test,True))
    assert len(q)==2500
    # Existing negative support cache. Only a match above the existing first cutoff could reach the new check.
    for i in np.flatnonzero(q>=param['cuts'][0]):
        key=test['ids'][i];alt=test['ids'][test['alt'][i]];t=full[alt]['reference']
        assert t!=full[key]['reference']
        raw=controlled_gain(read(DATA/full[key]['wav']))[0]
        obs=framed(asr,raw)
        result=statistics(obs,t,len(raw)/16000)
        other.append(dict(id=key,alt=alt,support=float(q[i]),ok=qualified(result),detail=result))
    summary['swapped_cached']=dict(total=len(q),above_initial_cut=len(other),admitted=sum(r['ok'] for r in other))
    out=dict(summary=summary,exposure='Fixed development controls. Only the retry qualification is evaluated. No fake human scores.',
             halves=diag,swaps=other,edges=sha(OUT/'edges18.json'),context=sha(OUT/'context18.py'))
    target.write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
    print(summary,flush=True)
if __name__=='__main__':run()
