"""Pinned, audited, offline PhoneticXeus. Cache the input to the last acoustic block only."""
from frames28 import material28
from frames import *
from score import policy,torch
import sys
B=OUT/'model9'
D=OUT/'external/phoneticxeus'
SOURCE='ad58bf20a60e9d0380327bd8b2d0e8e90a9b8de2adccbfb479f9b21ea85eda18'
def check_tree(weights):
    assert sha(D/'source.json')=='1cf699ab668c505822028c2eec9edea8312731b202ecf00fa454aeffd6801f68'
    group=json.loads((D/'source.json').read_text('utf8'))
    assert group['sha']=='ed64f14aeb0e903a80a825cf67a079aa8f93d3ac'
    checked=[]
    for z in group['siblings']:
        k=z['rfilename']
        if k.startswith('pxeus/') or k=='config.json':
            path=D/k
            assert D.resolve() in path.resolve().parents and path.stat().st_size==z['size']
            assert hashlib.sha1(b'blob '+str(z['size']).encode()+b'\0'+path.read_bytes()).hexdigest()==z['blobId']
            checked.append(k)
    assert {p.relative_to(D).as_posix() for p in (D/'pxeus').rglob('*.py')}<=set(checked)
    if weights:assert sha(D/'model.safetensors')==SOURCE
def build(weights=True):
    sys.addaudithook(policy)
    check_tree(weights)
    import setuptools,typeguard
    sys.path.insert(0,str(D))
    from pxeus.model.xeusphoneme.builders import build_xeus_pr
    cfg=json.loads((D/'config.json').read_text())
    assert cfg['interctc_layer_idx']==[4,8,12] and cfg['interctc_use_conditioning'] and cfg['sampling_rate']==16000
    net=build_xeus_pr(str(D/cfg['config_yaml']),vocab_file=str(D/cfg['vocab_file']),
        interctc_layer_idx=cfg['interctc_layer_idx'],interctc_use_conditioning=True)
    if weights:
        from safetensors.torch import load_file
        w=load_file(str(D/'model.safetensors'),device='cpu')
        assert all(k.startswith('model.') for k in w)
        net.load_state_dict({k[6:]:v for k,v in w.items()},strict=True,assign=True)
    return net.eval().requires_grad_(False)
@torch.inference_mode()
def encode(net,x,verify=False):
    capture=[]
    def hook(_,args):
        capture.extend(args)
    block=net.encoder.encoders[-1]
    token=block.register_forward_pre_hook(hook)
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            (final,med),lens=net.encode(torch.as_tensor(x[None,:],device='cuda'),torch.tensor([len(x)],device='cuda'))
            score=net.ctc.ctc_lo(final)
            if verify:
                check=net.encoder.after_norm(block(*capture)[0])
                assert torch.equal(final,check)
    finally:token.remove()
    seq=capture[0]
    assert seq.ndim==3 and seq.shape[1]==int(lens.item()) and seq.shape[-1]==1024
    assert bool(capture[1].all()) and [p[0] for p in med]==[4,8,12]
    assert torch.isfinite(seq).all() and torch.isfinite(score).all()
    return seq[0].float().cpu().numpy(),score[0].argmax(-1).cpu().numpy()
if __name__=='__main__' and sys.argv[1]=='shape':
    torch.set_num_threads(2)
    net=build(False)
    print(len(net.encoder.encoders),net.ctc.ctc_lo,[(name,list(v.shape)) for name,v in net.encoder.encoders[-1].named_parameters() if v.dim()==2],flush=True)
    a,p=encode(net.cuda(),np.random.default_rng(10).normal(size=64000).astype('float32'),True)
    print(a.shape,p.shape,flush=True)
def cache(net,part,limit):
    path=B/f'xeus33_{part}.npz'
    folder=B/f'xeus33_{part}'
    folder.mkdir(exist_ok=True)
    with np.load(B/f'hidden28_{part}.npz') as z:
        ids,n,peaks,lens=[z[k] for k in ('ids','n','ix','lens')]
    if path.is_file():
        with np.load(path) as r:
            assert str(r['base'])==SOURCE and np.array_equal(r['ids'],ids) and np.array_equal(r['ix'],peaks)
        print('present',part,sha(path),flush=True);return
    tic=time.perf_counter();sign=[];counts=[]
    for i,(k,x) in enumerate(material28(part,ids)):
        fp=hashlib.sha256(x.tobytes()).hexdigest()
        assert ids[i]==k
        target=folder/f'{i}.npz'
        if not target.is_file():
            a,p=encode(net,x,i%250==0)
            if a.shape!=(int(lens[i]),1024):
                raise ValueError((i,len(x),a.shape,lens[i]))
            tmp=target.with_suffix('.partial.npz')
            np.savez(tmp,id=k,hash=fp,base=SOURCE,seq=a,greedy=p)
            tmp.replace(target)
        with np.load(target) as r:
            assert str(r['base'])==SOURCE and r['hash']==fp and r['id']==k
            p=r['greedy']
            counts.append(int(np.sum((p!=0)&(p!=np.r_[-1,p[:-1]]))))
        sign.append(sha(target))
        if i==0 or (i+1)%250==0:
            print(part,i+1,'elapsed',round(time.perf_counter()-tic,1),'median phones',np.median(counts),'MiB',int(torch.cuda.max_memory_allocated()/2**20),flush=True)
        if limit and i+1>=limit:return
    assert len(sign)==len(ids) and np.median(counts)>3
    seq=np.empty((lens.sum(),1024),'float32')
    for i,off in enumerate(lens.cumsum()-lens):
        with np.load(folder/f'{i}.npz') as z:seq[off:off+lens[i]]=z['seq']
    tmp=path.with_suffix('.partial.npz')
    np.savez(tmp,ids=ids,n=n,ix=peaks,lens=lens,seq=seq,parts=sign,base=SOURCE,counts=counts)
    tmp.replace(path)
    print('finished',part,seq.shape,sha(path),round(time.perf_counter()-tic,1),flush=True)
if __name__=='__main__' and sys.argv[1]!='shape':
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.66)
    net=build()
    print('verified',SOURCE,'blocks',len(net.encoder.encoders),'classes',net.ctc.ctc_lo.out_features,flush=True)
    net=net.cuda()
    for part in sys.argv[2:]:
        cache(net,part,int(sys.argv[1]))
