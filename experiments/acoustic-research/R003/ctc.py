from frames import *
CTC=LOCAL/'models/pronunciation/ctc/hubert-base-phoneme-en-onnx'
class PhoneEncoder:
    def __init__(self):
        import onnxruntime as ort
        path=CTC/'hubert_phoneme_int8.onnx'
        if sha(path)!='87d0debefeef6ebbc2b5e5bcdafeeebf171714c424abe517c66cedac198eba06'.replace(' ',''):
            raise ValueError(sha(path))
        options=ort.SessionOptions()
        options.intra_op_num_threads=3
        options.inter_op_num_threads=1
        self.s=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    def __call__(self,x):
        q=self.s.run(None,{'input_values':((x-x.mean())/np.sqrt(x.var()+1e-7))[None,:]})[0][0]
        if not (q.shape[1]==43 and np.isfinite(q).all()):raise ValueError("invalid CTC output")
        return q
if __name__=='__main__':
    cache=OUT/'ctc'
    cache.mkdir(exist_ok=True)
    start=time.perf_counter()
    model=PhoneEncoder()
    rows=json.loads(MAN.read_text(encoding='utf-8-sig'))['recordings']
    for i,row in enumerate(rows,1):
        dest=cache/(row['id']+'.npy')
        if dest.exists():continue
        x=read(DATA/row['wav'])
        values=model(x)
        tmp=dest.with_suffix('.temp.npy')
        np.save(tmp,values)
        tmp.replace(dest)
        if i%250==0:print(i,round(time.perf_counter()-start,2),flush=True)

