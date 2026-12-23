# Built by export_asr.py. Uses only the local int8 files.
import os,sys,re,hashlib,json
from pathlib import Path
E=Path(__file__).resolve().parent/'reference-asr'
ROOT='3063c0bac631441ac6c6de4948971a52645a39c99d3d842ee6331411b94b4a34'
def digest(path):
    with path.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def verify_asr():
    if digest(E/'inventory.json')!=ROOT:raise ValueError('Reference ASR inventory changed')
    hashes=json.loads((E/'inventory.json').read_text('utf8'))
    for path,expected in hashes.items():
        if digest(E/path)!=expected:raise ValueError('Reference ASR file changed: '+path)
    return len(hashes)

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

class Parakeet:
    def __init__(self,threads=4):
        verify_asr()
        sys.path.insert(0,str(E))
        import sherpa_onnx as so
        path=E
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
