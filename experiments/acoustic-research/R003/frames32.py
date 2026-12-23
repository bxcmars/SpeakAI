"""Reproduce WavLM Large acoustic windows and store the input of the final four active blocks."""
from frames28 import material28
from frames import *
from stack import Alternative
from score import policy,torch
import sys
B=OUT/'model9'
SRC='fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d'
@torch.inference_mode()
def forward(net,x,ix):
    a=(x-x.mean())/np.sqrt(x.var()+1.e-7)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=net.net(torch.as_tensor(a[None,:],device='cuda'),output_hidden_states=True).hidden_states
    pos=torch.as_tensor(ix,device='cuda')
    loc=(pos[:,None]+torch.arange(-2,3,device='cuda')).clamp(0,h[0].shape[1]-1)
    sub=torch.stack([h[i][0][loc].float().mean(1) for i in net.layers],dim=1)
    y=torch.nn.functional.layer_norm(sub,(1024,)).half().cpu().numpy()
    return h[19][0].float().cpu().numpy(),y
def run(net,part,limit):
    folder=B/f'wav32_{part}'
    folder.mkdir(exist_ok=True)
    dest=B/f'wav32_{part}.npz'
    with np.load(B/(part+'.npz')) as d:
        ids,n=d['ids'],d['n'];ctx=d['ctx'][:,:5].copy()
    with np.load(B/f'hidden28_{part}.npz') as d:
        assert np.array_equal(d['ids'],ids) and np.array_equal(d['n'],n)
        peaks=d['ix'];lens=d['lens']
    if dest.is_file():
        with np.load(dest) as p:assert p['base']==SRC and np.array_equal(p['ids'],ids) and np.array_equal(p['ix'],peaks)
        print('present',part,sha(dest),flush=True);return
    start=time.perf_counter();errors=[];sign=[]
    for i,((k,x),l,r) in enumerate(zip(material28(part,ids),n.cumsum()-n,n,strict=True)):
        assert ids[i]==k
        a=peaks[l:l+r]
        path=folder/f'{i}.npz'
        h=hashlib.sha256(x.tobytes()+a.tobytes()).hexdigest()
        if not path.exists():
            v,z=forward(net,x,a)
            assert v.shape==(lens[i],1024) and np.isfinite(v).all()
            diff=abs(z.astype('float32')-ctx[l:l+r].astype('float32'))
            if diff.max()>.15 or diff.mean()>.002:raise ValueError((part,i,diff.max(),diff.mean()))
            temp=path.with_suffix('.partial.npz')
            np.savez(temp,id=k,src=SRC,hash=h,v=v,error=float(diff.max()));temp.replace(path)
        with np.load(path) as f:
            assert f['id']==k and f['hash']==h and f['src']==SRC
            errors.append(float(f['error']))
        sign.append(sha(path))
        if i==0 or (i+1)%250==0:print(part,i+1,round(time.perf_counter()-start,1),'peak error',max(errors),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        if limit and i+1==limit:return
    assert len(sign)==len(ids)
    v=np.empty((lens.sum(),1024),'float32')
    for i,o in enumerate(lens.cumsum()-lens):
        with np.load(folder/f'{i}.npz') as f:v[o:o+lens[i]]=f['v']
    tmp=dest.with_suffix('.partial.npz')
    np.savez(tmp,seq=v,lens=lens,ix=peaks,ids=ids,n=n,base=SRC,parts=sign,maximum_error=max(errors))
    tmp.replace(dest)
    print('done',part,len(ids),v.shape,max(errors),sha(dest),round(time.perf_counter()-start,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.45)
    sys.addaudithook(policy)
    model=Alternative('large')
    for part in sys.argv[2:]:run(model,part,int(sys.argv[1]))
