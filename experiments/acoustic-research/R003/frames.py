"""Extract reusable, unpadded frame sequences offline. No labels are read by the encoder."""
import os,json,time,wave,hashlib
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
LOCAL=ROOT/'local'
DATA=LOCAL/'data/pronunciation'
MAN=DATA/'speechocean762-manifest.json'
CRO=LOCAL/'models/crottc-if'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(OUT/'hf'),HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
def read(path):
    with wave.open(str(path),'rb') as f:
        if (f.getframerate(),f.getsampwidth(),f.getnchannels())!=(16000,2,1):raise ValueError("16 kHz mono PCM16 required")
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('float32')/32768
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Frames:
    layers=(6,12,18,24)
    def __init__(self,device='cuda',base=CRO):
        import torch
        from transformers import WavLMConfig,WavLMModel
        torch.set_num_threads(2)
        self.device=device
        self.t=torch
        path=base/'checkpoint/perceived_ssl.ckpt'
        assert sha(path)=='a1ff5b43b55c412e73381e8b257c9af3c2237fa71b76bac5119ca8b31a531ec4'
        net=WavLMModel(WavLMConfig.from_json_file(str(base/'wavlm/config.json')))
        weights=torch.load(path,map_location='cpu',weights_only=True)
        net.load_state_dict({k.removeprefix('model.'):v for k,v in weights.items()},strict=True)
        self.net=net.eval().to(device)
    def __call__(self,x):
        torch=self.t
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=self.device=='cuda'):
            inp=torch.as_tensor((x-x.mean())/np.sqrt(x.var()+1e-7),device=self.device)
            states=self.net(inp[None,:],output_hidden_states=True).hidden_states
            arr=torch.stack([states[l][0] for l in self.layers],dim=1).half().cpu().numpy()
        if not np.isfinite(arr).all():raise ValueError('non-finite frame')
        return arr
if __name__=='__main__':
    cache=OUT/'frames'
    cache.mkdir(exist_ok=True)
    start=time.perf_counter()
    model=Frames()
    print('loaded',time.perf_counter()-start,flush=True)
    rows=json.loads(MAN.read_text(encoding='utf-8-sig'))['recordings']
    for i,row in enumerate(rows,1):
        dest=cache/(row['id']+'.npy')
        if dest.exists():continue
        x=read(DATA/row['wav'])
        values=model(x)
        tmp=dest.with_suffix('.temp.npy')
        np.save(tmp,values)
        tmp.replace(dest)
        if i%250==0:print(i,round(time.perf_counter()-start,2),model.t.cuda.max_memory_allocated()/2**20,flush=True)

