"""Two new acoustic encoders, raw speech only. Models never receive text or speaker identity."""
from corpus import *
import sys,torch
from units import window
MODEL_DIR=OUT/'external'
class Alternative:
    def __init__(self,key,device='cuda'):
        self.device=device
        self.key=key
        self.layers=(5,10,15,20,23)
        if key=='robust':
            from transformers import Wav2Vec2ForCTC
            src=MODEL_DIR/'wav2vec2-large-robust-ft-libri-960h'
            if sha(src/'model.safetensors')!='01da1b7f46934191dc10ec3891878c537a634d1daf591a4e3c41133ba8173f08':raise ValueError('ASR weights')
            model,log=Wav2Vec2ForCTC.from_pretrained(str(src),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager')
            if any(log[k] for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError(log)
            self.net=model.wav2vec2
        elif key=='large':
            from transformers import WavLMModel,WavLMConfig
            src=MODEL_DIR/'wavlm-large'
            if sha(src/'pytorch_model.bin')!='fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d':raise ValueError('SSL weights')
            self.net=WavLMModel(WavLMConfig.from_json_file(str(src/'config.json')))
            weights=torch.load(src/'pytorch_model.bin',map_location='cpu',weights_only=True)
            weights={k.replace('pos_conv_embed.conv.weight_g','pos_conv_embed.conv.parametrizations.weight.original0').replace('pos_conv_embed.conv.weight_v','pos_conv_embed.conv.parametrizations.weight.original1'):v for k,v in weights.items()}
            self.net.load_state_dict(weights,strict=True)
        else:raise ValueError('model name')
        self.net.eval().to(device)
    @torch.inference_mode()
    def __call__(self,x,ix):
        y=(x-x.mean())/np.sqrt(x.var()+1e-7)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.device=='cuda'):
            h=self.net(torch.as_tensor(y[None,:],device=self.device),output_hidden_states=True).hidden_states
        t=torch.as_tensor(ix,device=self.device)
        positions=(t[:,None]+torch.arange(-2,3,device=self.device)).clamp(0,h[0].shape[1]-1)
        features=torch.stack([h[i][0][positions].float().mean(1) for i in self.layers],dim=1)
        features=torch.nn.functional.layer_norm(features,(1024,))
        out=features.half().cpu().numpy()
        if not np.isfinite(out).all():raise ValueError('nonfinite features')
        return out
def extract(key,split):
    dest=OUT/('alt_bf_'+key)
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    enc=Alternative(key)
    rows=[r for r in load_rows() if (r['part']=='test')==(split=='test')]
    a=time.perf_counter()
    for i,r in enumerate(rows,1):
        k=r['id']
        target=dest/(k+'.npy')
        if not target.exists():
            with np.load(OUT/'neutral'/(k+'.npz')) as z:ix=z['ix']
            h=enc(read(DATA/r['wav']),ix)
            assert h.shape==(len(ix),5,1024)
            temp=target.with_suffix('.new.npy')
            np.save(temp,h)
            temp.replace(target)
        if i in [1,10] or i%250==0:print(key,split,i,round(time.perf_counter()-a,2),'peakMB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':extract(*sys.argv[1:])
