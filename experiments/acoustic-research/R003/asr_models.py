"""Audio-only ASR alternatives. The prompt is never passed to the decoder."""
from frames import *
import re,sys
E=OUT/'external'
def tokens(t):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*",t.replace('’',"'").lower())
def make(text,s,e):
    words=tokens(text)
    return [dict(text=w,start=float(s) if len(words)==1 else None,end=float(e) if len(words)==1 else None) for w in words]
def word_chunks(pieces,starts,duration,ends=None):
    acc=[];current='';s=None;e=None
    for i,(piece,a) in enumerate(zip(pieces,starts)):
        if piece.startswith(('▁',' ','|')) and current:
            if s is not None:acc.extend(make(current,s,min(e,duration)))
            current='';s=None
        t=piece.lstrip('▁ |')
        if not t:continue
        if s is None:s=max(0.,a)
        current+=t
        e=ends[i] if ends is not None else (min(a+.46,starts[i+1]) if i+1<len(starts) else min(duration,a+.30))
        e=max(a+.02,e)
    if current:acc.extend(make(current,s,min(e,duration)))
    return acc
class Whisper:
    def __init__(self,name='base',device='cpu',level=None,threads=4):
        from faster_whisper import WhisperModel
        d={'base':LOCAL/'models/asr/faster-whisper-base.en','med':E/'faster-whisper-medium.en',
           'distil':E/'distil-large-v3.5-ct2','small':E/'faster-whisper-small.en'}[name]
        self.model=WhisperModel(str(d),device=device,compute_type=level or ('float16' if device=='cuda' else 'float32'),
           cpu_threads=threads,local_files_only=True)
    def __call__(self,x):
        stream,_=self.model.transcribe(x,language='en',beam_size=5,temperature=0.,word_timestamps=True,vad_filter=False,condition_on_previous_text=False)
        out=list(stream)
        words=[v for s in out for z in s.words or [] for v in make(z.word,z.start,z.end)]
        return dict(words=words,transcript=' '.join(s.text.strip() for s in out))
class Parakeet:
    def __init__(self,threads=4):
        sys.path.insert(0,str(E/'sherpa-py'))
        import sherpa_onnx as so
        path=E/'sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8'
        self.rec=so.OfflineRecognizer.from_transducer(encoder=str(path/'encoder.int8.onnx'),decoder=str(path/'decoder.int8.onnx'),
          joiner=str(path/'joiner.int8.onnx'),tokens=str(path/'tokens.txt'),model_type='nemo_transducer',num_threads=threads)
    def __call__(self,x):
        stream=self.rec.create_stream()
        stream.accept_waveform(16000,x)
        self.rec.decode_stream(stream)
        result=stream.result
        pieces=list(result.tokens);starts=list(result.timestamps)
        w=word_chunks(pieces,starts,len(x)/16000)
        return dict(words=w,transcript=result.text,parts=pieces,anchors=starts)
class Robust:
    def __init__(self,device='cuda'):
        import torch
        from transformers import Wav2Vec2ForCTC
        path=E/'wav2vec2-large-robust-ft-libri-960h'
        self.model=Wav2Vec2ForCTC.from_pretrained(str(path),use_safetensors=True,local_files_only=True,attn_implementation='eager')
        self.vocab={v:k for k,v in json.loads((path/'vocab.json').read_text()).items()}
        self.model.eval().to(device)
        self.device=device
        self.t=torch
    def forward(self,signal,hidden=False):
        torch=self.t
        x=(signal-signal.mean())/np.sqrt(signal.var()+1e-7)
        x=torch.as_tensor(x[None,:],device=self.device)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.device=='cuda'):
            out=self.model(x,output_hidden_states=hidden)
        return out
    def __call__(self,x):
        q=self.forward(x)
        if not self.t.isfinite(q.logits).all():raise ValueError('Non-finite acoustic output')
        peaks=q.logits[0].argmax(-1).cpu().numpy()
        idx=np.flatnonzero((peaks>3)&(peaks!=np.r_[-1,peaks[:-1]]))
        pieces=[self.vocab[peaks[t]] for t in idx]
        w=word_chunks(pieces,np.maximum(.02*idx-.04,0),len(x)/16000,.02*idx+.08)
        return dict(words=w,transcript=''.join(pieces).replace('|',' ').strip())
def build(name,device='cpu',level=None):
    if name=='para':return Parakeet()
    if name=='robust':return Robust(device)
    return Whisper(name,device,level)
