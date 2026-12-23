"""Re-use exactly the old 336-utterance external phonetic regression list. No reading of ratings."""
from frames import *
import sys
sys.path.insert(0,str(OUT/'runtime8'))
from score import load_file,policy,Neutral,Zipa,Alternative,alternate_context,combine,zipseg,word_data,word_margins,controlled_gain,torch
def run():
    torch.set_num_threads(2)
    p=OUT/'model9/arc.npz'
    if p.exists():print('current',sha(p));return
    D=OUT/'external/l2arctic'
    index=json.loads((D/'corpus.json').read_text('utf8'))
    prompts=json.loads((D/'locked.json').read_text('utf8'))['selection']
    assert len({r['wav_sha'] for r in index})==len(index)==336
    hub=Neutral();large=Alternative('large');zipa=Zipa()
    fields=['ctx','tar','wi','num','cov','zip','margins']
    rows=[];start=time.perf_counter()
    for i,r in enumerate(index,1):
        path=D/'corpus'/r['speaker']/(r['prompt']+'.wav')
        assert sha(path)==r['wav_sha']
        text=prompts[r['group']][r['prompt']]
        x,bad=load_file(path)
        assert not bad,(r['id'],bad)
        x=controlled_gain(x)[0]
        q,h=hub(x)
        z,al=combine(x,text,np.zeros((len(q),4,768),'float16'),q,h)
        assert not al['unresolved']
        z['ctx']=alternate_context(z['h'],large(x,z['ix']))
        zz=zipa(x)
        z['zip']=zipseg({'p'+str(j):v for j,v in enumerate(zz)},z['ix']).astype('float16')
        z['margins']=word_margins(q,zz[0],z['tar'],z['wi'],word_data(q,text))
        rows.append(dict(id=r['id'],**{k:z[k] for k in fields}))
        if i in [1,10] or i%84==0:print('arc',i,round(time.perf_counter()-start,2),flush=True)
    dat={k:(np.stack if k=='cov' else np.concatenate)([v[k] for v in rows]) for k in fields}
    dat.update(n=[len(r['tar']) for r in rows],nw=[len(r['margins']) for r in rows],ids=[r['id'] for r in rows])
    np.savez(p,**dat)
    print('exact source list',len(rows),sha(p))
if __name__=='__main__':
    sys.addaudithook(policy)
    run()
