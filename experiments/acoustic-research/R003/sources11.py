"""Diagnostic modality attribution over existing repeated-prompt cache. No labels/parameters fitted."""
from data9 import *
import itertools,math
def work(name):
    records=[json.loads(s) for s in (OUT/'runtime8_learners_cpu.jsonl').read_text('utf8').splitlines()]
    d=load('learn')
    rec={(z['actor'],z['statement'],z['rep']):z for z in records}
    idx={k:i for i,k in enumerate(d['ids'])}
    group=sorted(set(k[:2] for k in rec))
    i,j=np.array([[idx[rec[s,k,r]['key']] for r in [1,2]] for s,k in group if all(rec[s,k,r]['research_score']!=None for r in [1,2])]).T
    assert len(i)==68
    a=batch(d,i)[0];b=batch(d,j)[0]
    assert all(torch.equal(a[q],b[q]) for q in [0,1,5])
    channels={'phone_acoustic':2,'wavlm_hubert':3,'sentence_acoustic':4,'zipa':6,'word_competition':7}
    keys=list(channels);c=len(keys)
    values=torch.zeros(1<<c,len(i),device=DEVICE)
    cfg=json.loads((BASE/(name+'_cal.json')).read_text('utf8'))
    with torch.inference_mode():
        for model in cfg['models']:
            for fold in range(5):
                m=model_for(BASE/model/f'fold{fold}.pt')
                for h in range(1<<c):
                    fields=list(a)
                    for bit,k in enumerate(keys):
                        if h&(1<<bit):fields[channels[k]]=b[channels[k]]
                    with torch.autocast('cuda',dtype=torch.float16):
                        pred=m(*fields)[0]
                    values[h]+=(75+20*pred[:,0]).clamp(0,100)/(len(cfg['models'])*5)
    v=values.cpu().numpy().astype('float64')
    diff=v[-1]-v[0]
    share={}
    for bit,key in enumerate(keys):
        add=np.zeros(len(i));f=1<<bit
        for h in range(1<<c):
            if not h&f:add+=(v[h|f]-v[h])/c/math.comb(c-1,h.bit_count())
        share[key]=add
    assert np.max(abs(diff-sum(share.values())))<1.e-6
    print('uncalibrated overall only',name,'pairs',len(i),'max',round(max(abs(diff)),3),flush=True)
    result={}
    for key,a in {'overall':diff,**share}.items():
        q=dict(mean=float(abs(a).mean()),q95=float(np.percentile(abs(a),95)),contribution=float(a@diff/(diff@diff)),mean_gt8=float(abs(a[abs(diff)>8]).mean()) if (abs(diff)>8).any() else None)
        print(key,*[round(v,3) if v!=None else '-' for v in q.values()],flush=True)
        result[key]=q
    (BASE/(name+'_source.json')).write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':work(sys.argv[1])
