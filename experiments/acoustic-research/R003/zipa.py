from frames import *
import sys
PR=LOCAL/'models/pronunciada'
Z=PR/'models/zipa-small-crctc-500k/model.fp16.emb-fp16-enc0-enc1-enc2-enc3-enc4-enc5-final.onnx'
def runtime():
    sys.path.insert(0,str(PR/'site'))
    os.environ['PRONUNCIADA_CACHE']=str(PR)
    os.environ['PRONUNCIADA_KEEP_DOWNLOAD']='1'
    os.environ['PRONUNCIADA_PREOPT']='0'
    if sha(Z)!='e3e2907b05d47fe9a1c3e72e97029c5459adb6ed290ca0fb5f04c22b8bb1c0a3':raise ValueError('weights')
class Zipa:
    def __init__(self):
        runtime()
        import onnxruntime as ort
        from pronunciada.audio import fbank
        self.fbank=fbank
        opt=ort.SessionOptions()
        opt.log_severity_level=3
        opt.intra_op_num_threads=2
        opt.inter_op_num_threads=1
        opt.enable_mem_pattern=False
        self.s=ort.InferenceSession(str(Z),opt,providers=['CPUExecutionProvider'])
    def __call__(self,x):
        f=self.fbank(x)
        y=self.s.run(None,dict(x=f[None,:,:],x_lens=np.array([len(f)],np.int64)))
        n=int(y[1][0])
        v=[t[:,0,:] if t.shape[1]==1 else t[0] for t in y[2:]]
        if not all(len(q)>=n for q in v):raise ValueError([q.shape for q in v])
        return [y[0][0,:n].astype(np.float32)]+[q[:n].astype(np.float16) for q in v]
if __name__=='__main__':
    cache=OUT/'zip'
    cache.mkdir(exist_ok=True)
    start=time.perf_counter()
    model=Zipa()
    rows=json.loads(MAN.read_text(encoding='utf-8-sig'))['recordings']
    for i,row in enumerate(rows,1):
        dest=cache/(row['id']+'.npz')
        if dest.exists():continue
        x=read(DATA/row['wav'])
        values=model(x)
        if i==1: print([q.shape for q in values],flush=True)
        tmp=dest.with_suffix('.temp.npz')
        np.savez(tmp,**{'p'+str(k):v for k,v in enumerate(values)})
        tmp.replace(dest)
        if i%250==0:print(i,round(time.perf_counter()-start,2),flush=True)

