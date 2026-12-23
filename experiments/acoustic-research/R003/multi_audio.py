"""Cross-lingual self-supervised branches. No transcripts or labels enter the encoder."""
from corpus import *
import sys,torch
MODEL_DIR=OUT/'external'
class Multilingual:
    def __init__(self,key,device='cuda'):
        self.device=device
        self.key=key
        self.layers=(5,10,15,20,23)
        self.front=None
        if key=='xls':
            from transformers import Wav2Vec2ForPreTraining,Wav2Vec2Config
            src=MODEL_DIR/'wav2vec2-xls-r-300m'
            if sha(src/'pytorch_model.bin')!='d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0':raise ValueError('XLS-R weights')
            model=Wav2Vec2ForPreTraining(Wav2Vec2Config.from_json_file(str(src/'config.json')))
            weights=torch.load(src/'pytorch_model.bin',map_location='cpu',weights_only=True)
            weights={k.replace('pos_conv_embed.conv.weight_g','pos_conv_embed.conv.parametrizations.weight.original0').replace('pos_conv_embed.conv.weight_v','pos_conv_embed.conv.parametrizations.weight.original1'):v for k,v in weights.items()}
            model.load_state_dict(weights,strict=True)
            self.net=model.wav2vec2
        elif key=='bert':
            from transformers import Wav2Vec2BertModel,SeamlessM4TFeatureExtractor
            src=MODEL_DIR/'w2v-bert-2.0'
            if sha(src/'model.safetensors')!='eb890c9660ed6e3414b6812e27257b8ce5454365d5490d3ad581ea60b93be043':raise ValueError('w2v-BERT weights')
            self.net,info=Wav2Vec2BertModel.from_pretrained(str(src),local_files_only=True,use_safetensors=True,output_loading_info=True,attn_implementation='eager')
            if any(info[n] for n in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise RuntimeError(info)
            self.front=SeamlessM4TFeatureExtractor.from_pretrained(str(src),local_files_only=True)
        else:raise ValueError(key)
        self.net.eval().to(device)
    @torch.inference_mode()
    def __call__(self,x,ix):
        if self.front is None:
            y=(x-x.mean())/np.sqrt(x.var()+1e-7)
            inp=dict(input_values=torch.as_tensor(y[None,:],device=self.device))
        else:
            inp=self.front(x,sampling_rate=16000,return_tensors='pt',padding=False)
            inp={k:v.to(self.device) for k,v in inp.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.device=='cuda'):
            h=self.net(**inp,output_hidden_states=True).hidden_states
        if abs(h[0].shape[1]-len(x)//320)>3:raise ValueError('Inconsistent temporal stride')
        t=torch.as_tensor(ix,device=self.device)
        index=(t[:,None]+torch.arange(-2,3,device=self.device)).clamp(0,h[0].shape[1]-1)
        features=torch.stack([h[i][0][index].float().mean(1) for i in self.layers],dim=1)
        features=torch.nn.functional.layer_norm(features,(1024,))
        out=features.half().cpu().numpy()
        if not np.isfinite(out).all():raise ValueError('non-finite execution')
        return out
def extract(key,split):
    d=OUT/('alt_bf_'+key)
    d.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    t=time.perf_counter()
    enc=Multilingual(key)
    rows=[r for r in load_rows() if (r['part']=='test')==(split=='test')]
    for i,r in enumerate(rows,1):
        p=d/(r['id']+'.npy')
        if not p.is_file():
            with np.load(OUT/'neutral'/(r['id']+'.npz')) as z:ix=z['ix']
            h=enc(read(DATA/r['wav']),ix)
            if h.shape!=(len(ix),5,1024):raise ValueError('shape')
            temp=p.with_suffix('.tmp.npy')
            np.save(temp,h)
            temp.replace(p)
        if i in [1,10] or i%250==0:print(key,split,i,round(time.perf_counter()-t,2),'MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
if __name__=='__main__':extract(*sys.argv[1:])

