"""Pair each adapted backbone with its frozen matching two heads. No human labels or ASR read."""
from encoder32 import *
import gc
def read_top(kind,k):
    source=BASE/f'w32_{kind}'/f'fold{k}.pt'
    obj=torch.load(source,map_location='cpu',weights_only=True)
    cfg=obj['config']
    assert cfg['mode']==kind and cfg['fold']==k and cfg['weights']==SRC
    assert cfg['code']==sha(OUT/'encoder32.py')+sha(OUT/'train32.py')
    model=LastFour(kind)
    assert {n for n,p in model.named_parameters() if p.requires_grad}==set(obj['weights'])
    with torch.no_grad():
        for n,p in model.named_parameters():
            if p.requires_grad:p.copy_(obj['weights'][n])
    return model.eval().cuda().requires_grad_(False),sha(source)
def score(stage,u):
    with torch.autocast('cuda',dtype=torch.float16):
        pairs=[m(*u) for m in stage]
    half=lambda f:.5*sum(f(r) for r in pairs)
    return dict(pred=half(lambda r:(r[0].cpu().numpy()*q.YS+q.Y0).clip(0,100)),
        word=half(lambda r:(r[1].cpu().numpy()*20+80).clip(0,100)),
        phones=half(lambda r:r[2].softmax(-1).cpu().numpy()),
        ordinal=half(lambda r:r[3].sigmoid().cpu().numpy()),
        aux=half(lambda r:r[4].sigmoid().cpu().numpy()))
@torch.no_grad()
def evaluate(part,k,d,ref,kinds):
    stage=heads(k)
    nets={mode:read_top(mode,k) for mode in kinds}
    outputs={mode:{} for mode in [*kinds,'origin']}
    for idx in groups(d,np.arange(len(d['ids'])),limit=16):
        x,l,peaks,u,info=tensors(d,idx)
        base=ref.reference(x,l,peaks)
        for mode,v in outputs.items():
            if mode=='origin':w=u
            else:
                layer=u[3][:,:,3:5].float()+(nets[mode][0](x,l,peaks)-base)
                w=form(u,layer)
            for key,arr in score(stage,w).items():
                if key not in v:
                    shape=(len(d['ids']),*arr.shape[1:]) if key!='phones' else (len(d['ids']),max(d['n']),3)
                    v[key]=np.zeros(shape,'float32')
                if key=='phones':v[key][idx,:arr.shape[1]]=arr
                else:v[key][idx]=arr
    for mode,o in outputs.items():
        assert all(np.isfinite(t).all() for t in o.values())
        folder=BASE/f'w32_{mode}';folder.mkdir(exist_ok=True)
        q.safe_write(folder/f'{part}_{k}.npz',ids=d['ids'],source=nets[mode][1] if mode!='origin' else SRC,**o)
def main(part):
    kinds=['lora','thaw']
    torch.cuda.set_per_process_memory_fraction(.58)
    d=load_data(part);reference=Difference()
    start=time.perf_counter()
    for k in range(5):
        if not all((BASE/f'w32_{kind}'/f'{part}_{k}.npz').is_file() for kind in [*kinds,'origin']):
            evaluate(part,k,d,reference,kinds)
        print(part,k,round(time.perf_counter()-start,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        gc.collect()
    for kind in [*kinds,'origin']:
        root=BASE/f'w32_{kind}'
        pack=[];hashes=[]
        for k in range(5):
            z=dict(np.load(root/f'{part}_{k}.npz'))
            assert np.array_equal(z.pop('ids'),d['ids'])
            digest=sha(root/f'fold{k}.pt') if kind!='origin' else SRC
            assert z.pop('source')==digest
            hashes.append(digest);pack.append(z)
        q.safe_write(root/f'{part}.npz',ids=d['ids'],sources=hashes,**{key:np.mean([r[key] for r in pack],0,dtype=float) for key in pack[0]})
if __name__=='__main__':
    for part in sys.argv[1:]:main(part)
