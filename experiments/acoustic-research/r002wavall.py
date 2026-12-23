import os,time,json,wave
from pathlib import Path
out=Path(__file__).parent
root=out.parents[1]
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(out/'hf'),HF_HUB_DISABLE_TELEMETRY='1')
import torch,numpy as np
from transformers import WavLMConfig,WavLMModel
torch.set_num_threads(2)
base=root/'local/models/crottc-if'
cfg=WavLMConfig.from_json_file(str(base/'wavlm/config.json'))
model=WavLMModel(cfg)
weights=torch.load(base/'checkpoint/perceived_ssl.ckpt',map_location='cpu',weights_only=True)
model.load_state_dict({k.removeprefix('model.'):v for k,v in weights.items()},strict=True)
del weights
model.eval().to('cuda')
data=root/'local/data/pronunciation'
paths={z['id']:data/z['wav'] for z in json.loads((data/'speechocean762-manifest.json').read_text(encoding='utf-8-sig'))['recordings']}
ids=list(json.loads((out/'energy.json').read_text()))
start=time.perf_counter()
vec=[]
with torch.inference_mode():
    for k in ids:
        with wave.open(str(paths[k])) as f:
            assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,1)
            x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('float32')/32768
        x=torch.as_tensor((x-x.mean())/np.sqrt(x.var()+1e-7),device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            states=model(x[None,:],output_hidden_states=True).hidden_states
        vec.append(torch.stack([states[i][0].float().mean(0) for i in [6,12,24]]).cpu().numpy())
        if len(vec)%100==0:print(len(vec),time.perf_counter()-start,torch.cuda.max_memory_allocated()/2**20,flush=True)
assert np.isfinite(vec).all()
np.savez(out/'r002wavall.npz',ids=ids,vec=vec)
