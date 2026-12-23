from r002data import *
from scipy.io import wavfile
from scipy.special import softmax
import onnxruntime as ort,time
paths={z['id']:p.parent/z['wav'] for z in json.loads(p.read_text(encoding='utf-8-sig'))['recordings']}
model=next(root.glob('local/models/pronunciation/ctc/*/hubert_phoneme_int8.onnx'))
blank=json.loads(model.with_name('config.json').read_text())['pad_token_id']
o=ort.SessionOptions()
o.intra_op_num_threads=4
s=ort.InferenceSession(str(model),o,providers=['CPUExecutionProvider'])
cache=out/'r002allhub.jsonl'
done={json.loads(line)[0] for line in cache.read_text().splitlines()} if cache.exists() else set()
from collections import defaultdict
groups=defaultdict(list)
for rows in sets:
    for z in rows:groups[z['speaker']].append(z['id'])
rng=np.random.default_rng(2026)
for ids in groups.values():rng.shuffle(ids)
start=time.perf_counter()
with cache.open('a') as f:
    for i in range(20):
        for ids in groups.values():
            if i>=len(ids) or ids[i] in done:continue
            k=ids[i]
            sr,x=wavfile.read(paths[k])
            assert sr==16000
            x=x.astype('float32')/32768
            x=(x-x.mean())/np.sqrt(x.var()+1e-7)
            q=softmax(s.run(None,{'input_values':x[None,:]})[0][0],axis=1)
            t=q.argmax(1)
            mask=t!=blank
            ent=-(q*np.log(q+1e-12)).sum(1)
            v=[mask.mean(),np.mean(t[1:]!=t[:-1]),*np.percentile(ent,[25,50,75,90]),*np.percentile(q[mask].max(1) if mask.any() else [0],[10,50,90]),q[:,blank].mean()]
            f.write(json.dumps([k,v],default=float)+'\n')
            f.flush()
            done.add(k)
            if len(done)%100==0: print(len(done),time.perf_counter()-start,flush=True)
