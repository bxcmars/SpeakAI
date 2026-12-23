"""One acoustic cache of existing learner cases for development regressions, preserving the V8 eligibility mask."""
from real_checks import pairs
from frames import *
import sys
sys.path.insert(0,str(OUT/'runtime8'))
from score import load_file,policy,Neutral,Zipa,Alternative,alternate_context,combine,zipseg,word_data,word_margins,controlled_gain,torch,Voice
from capacity8 import voice_evidence
def run():
    torch.set_num_threads(2)
    p=OUT/'model9/learn.npz'
    if p.exists():raise FileExistsError(p)
    log=[json.loads(x) for x in (OUT/'runtime8_learners_cpu.jsonl').read_text('utf8').splitlines()]
    assert len(log)==144 and len(set(r['key'] for r in log))==144
    hub=Neutral();large=Alternative('large');zipa=Zipa();voice=Voice()
    fields=['ctx','tar','wi','num','cov','zip','margins','audio']
    rows=[]
    tic=time.perf_counter()
    for i,((info,path,text),case) in enumerate(zip(pairs('learners'),log),1):
        assert info['key']==case['key'] and info['source_hash']==case['source_hash']
        if info['skip']:continue
        x,bad=load_file(path,info['start'],info['end'])
        assert not bad
        x=controlled_gain(x)[0]
        q,h=hub(x)
        z,al=combine(x,text,np.zeros((len(q),4,768),'float16'),q,h)
        assert not al['unresolved']
        z['ctx']=alternate_context(z['h'],large(x,z['ix']))
        zz=zipa(x)
        z['zip']=zipseg({'p'+str(j):v for j,v in enumerate(zz)},z['ix']).astype('float16')
        z['margins']=word_margins(q,zz[0],z['tar'],z['wi'],word_data(q,text))
        z['audio']=voice_evidence(x,voice.frames(x),z['tar'])[0]
        rows.append(dict(id=case['key'],valid=case['research_score'] is not None,**{k:z[k] for k in fields}))
        if i%48==0:print(i,len(rows),round(time.perf_counter()-tic,1),flush=True)
    data={k:(np.stack if k in ['cov','audio'] else np.concatenate)([r[k] for r in rows]) for k in fields}
    data.update(n=[len(r['tar']) for r in rows],nw=[len(r['margins']) for r in rows],ids=[r['id'] for r in rows],valid=[r['valid'] for r in rows])
    assert sum(data['valid'])==140
    np.savez(p,**data)
    print('learner cache',len(rows),sha(p))
if __name__=='__main__':
    sys.addaudithook(policy)
    run()
