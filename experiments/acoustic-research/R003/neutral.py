"""Precomputed phoneme features from the LibriSpeech checkpoint. Does not use Pronunciada scores."""
from units import segments,zipseg
from align import *
from network import energy
import torch
HUB=OUT/'external/hubert-base-phoneme-en'
class Neutral:
    def __init__(self,device='cuda'):
        from transformers import HubertForCTC
        if sha(HUB/'model.safetensors')!='e7d96d8777cd5f6061851a38eab4f42526d14ffbb71b30419791e6dc6b7c4042':raise ValueError('source mismatch')
        if json.loads((HUB/'vocab.json').read_text())!=V:raise ValueError('vocabulary mismatch')
        self.model,info=HubertForCTC.from_pretrained(str(HUB),use_safetensors=True,local_files_only=True,output_loading_info=True,attn_implementation='eager')
        if any(info[k] for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError(info)
        self.model.eval().to(device)
        self.device=device
    @torch.inference_mode()
    def __call__(self,signal):
        x=(signal-signal.mean())/np.sqrt(signal.var()+1e-7)
        inp=torch.as_tensor(x[None,:],device=self.device)
        with torch.autocast('cuda',dtype=torch.float16,enabled=self.device=='cuda'):
            result=self.model(inp,output_hidden_states=True)
        q=result.logits[0].float().cpu().numpy()
        h=torch.stack([result.hidden_states[i][0] for i in (6,12)],1).half().cpu().numpy()
        if not (np.isfinite(q).all() and np.isfinite(h).all()):raise ValueError('nonfinite')
        return q,h
def combine(signal,text,base,q,hub):
    from units import window
    ix,tar,wi,num,h=segments(base,q,text)
    ctx=np.concatenate([h,window(hub,ix)],1)
    values,info=analyze(q,text,True)
    cov=np.r_[energy(signal,text),values]
    return dict(ix=ix,tar=tar,wi=wi,num=num,h=ctx.astype('float16'),cov=cov),info
def extract():
    cache=OUT/'neutral'
    cache.mkdir(exist_ok=True)
    from corpus import load_rows
    torch.set_num_threads(2)
    encoder=Neutral()
    rows=load_rows()
    s=time.perf_counter()
    for part in ['train','test']:
        ids=[];cov=[];extra=[]
        for r in rows:
            if (r['part']=='test')!=(part=='test'):continue
            k=r['id']
            dest=cache/(k+'.npz')
            if not dest.exists():
                signal=read(DATA/r['wav'])
                q,hub=encoder(signal)
                z,info=combine(signal,r['reference'],np.load(OUT/'base'/(k+'.npy')),q,hub)
                assert not info['unresolved']
                tmp=dest.with_suffix('.tmp.npz')
                np.savez(tmp,**z,logits=q)
                tmp.replace(dest)
            with np.load(dest) as v:
                cov.append(v['cov']);ix=v['ix']
            with np.load(OUT/'zip'/(k+'.npz')) as zz:
                extra.append(zipseg(zz,ix).astype('float16'))
            ids.append(k)
            if len(ids)%500==0:print(part,len(ids),round(time.perf_counter()-s,2),int(torch.cuda.max_memory_allocated()/2**20),flush=True)
        np.savez(OUT/('neutral_'+part+'.npz'),ids=ids,x=cov)
        np.savez(OUT/('nz_'+part+'.npz'),ids=ids,seq=np.concatenate(extra),n=[len(x) for x in extra])
if __name__=='__main__':extract()
