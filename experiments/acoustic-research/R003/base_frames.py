from frames import *
BASE=OUT/'external/wavlm-base-plus'
class BaseFrames(Frames):
    layers=(3,6,9,12)
    def __init__(self,device='cuda',base=BASE):
        import torch
        from transformers import WavLMConfig,WavLMModel
        torch.set_num_threads(2)
        self.device=device
        self.t=torch
        path=base/'pytorch_model.bin'
        if sha(path)!='3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51':
            raise ValueError('unknown checkpoint')
        net=WavLMModel(WavLMConfig.from_json_file(str(base/'config.json')))
        weights=torch.load(path,map_location='cpu',weights_only=True)
        remapped={k.replace('pos_conv_embed.conv.weight_g','pos_conv_embed.conv.parametrizations.weight.original0').replace('pos_conv_embed.conv.weight_v','pos_conv_embed.conv.parametrizations.weight.original1'):v for k,v in weights.items()}
        net.load_state_dict(remapped,strict=True)
        self.net=net.eval().to(device)
if __name__=='__main__':
    cache=OUT/'base'
    cache.mkdir(exist_ok=True)
    start=time.perf_counter()
    model=BaseFrames()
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

