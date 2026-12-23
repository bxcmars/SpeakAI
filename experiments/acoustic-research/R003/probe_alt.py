"""Check for mixed-precision instability before generating supervision-free features."""
from asr_bench import *
import torch
def probe():
    enc=Robust('cuda')
    samples=[next(inputs(group)) for group in ('local','arctic','epa')]
    for k,wav,ref in samples:
        x=signal(wav)
        print(k,len(x),float(x.std()),flush=True)
        t=torch.tensor((x-x.mean())/np.sqrt(x.var()+1e-7),device='cuda')
        for dtype in [torch.float16,torch.bfloat16,torch.float32]:
            with torch.inference_mode(),torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):
                out=enc.model(t[None,:],output_hidden_states=True)
            arg=out.logits[0].float().cpu().numpy()
            nonfinite=[i for i,v in enumerate(out.hidden_states) if not torch.isfinite(v).all()]
            peaks=arg.argmax(1)
            ix=np.flatnonzero((peaks>3)&(peaks!=np.r_[-1,peaks[:-1]]))
            print(dtype,nonfinite[:3],np.isfinite(arg).mean(),''.join(enc.vocab[y] for y in peaks[ix])[:70],flush=True)
if __name__=='__main__':probe()
