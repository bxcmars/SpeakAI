"""Locked prompts are read from the original source list. Expert tiers never enter inference."""
import json,sys,time
from pathlib import Path
from collections import Counter
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT/'SpeakAI-Score'))
from score import Scorer,VERSION,ROOT_DIGEST,policy,sha,torch,np
from stack import V
D=OUT/'external/l2arctic'
phone={n:k for k,n in V.items()}
class Probe(Scorer):
    def __init__(self,device):
        super().__init__(device)
        self.handles=[]
        self.out=[]
        for j,net in self.grains:
            if j in self.config['evidence']:
                self.handles.append(net.register_forward_hook(self.listen))
    def listen(self,net,inp,out):
        self.out.append((out[2][0].softmax(-1)[:,0],out[3][0,:,1].sigmoid()))
    def estimate(self,z,zipx,w):
        self.out.clear()
        scores=super().estimate(z,zipx,w)
        ph,wd=zip(*self.out)
        prob=torch.stack(ph).mean(0).cpu().numpy()
        self.meta=dict(phones=[dict(word=int(i),p=phone[int(s)],t=round(.02*int(ix)+.0125,5),risk=float(a)) for i,s,ix,a in zip(z['wi'],z['tar'],z['ix'],prob)],
          word_risk=torch.stack(wd).mean(0)[:len(w)].cpu().tolist())
        self.out.clear()
        return scores
def sources():
    rows=json.loads((D/'corpus.json').read_text('utf8'))
    prompts=json.loads((D/'locked.json').read_text('utf8'))['selection']
    assert len({r['wav_sha'] for r in rows})==len(rows)==336
    for r in rows:
        p=D/'corpus'/r['speaker']/(r['prompt']+'.wav')
        assert sha(p)==r['wav_sha']
        yield r['id'],p,prompts[r['group']][r['prompt']]
def run(label):
    sys.addaudithook(policy)
    s=Probe('cuda')
    log=OUT/f'arctic_{label}.jsonl'
    old=[json.loads(z) for z in log.read_text('utf8').splitlines()] if log.exists() else []
    assert all(z['root']==ROOT_DIGEST and z['model']==VERSION for z in old)
    done={r['id'] for r in old}
    with log.open('a',encoding='utf8') as g:
        for i,(k,wav,prompt) in enumerate(sources()):
            if k in done:continue
            s.meta={}
            st=time.perf_counter()
            row=s.score(wav,prompt)
            assert row['official_score'] is None
            r=dict(id=k,root=ROOT_DIGEST,runtime=time.perf_counter()-st,**row,**s.meta)
            print(json.dumps(r,allow_nan=False),file=g,flush=True)
            old.append(r)
            if (i+1)%84==0:print(i+1,Counter(x['reason'] for x in old),flush=True)
    print(len(old),'result',Counter(x['reason'] for x in old),flush=True)
if __name__=='__main__':run(sys.argv[1])
