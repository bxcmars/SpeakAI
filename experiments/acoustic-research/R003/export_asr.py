"""Keep the fully local Parakeet recognizer distinct from the regression model."""
from export_runtime import definitions,copy,dest,OUT,sha
import zipfile,json,shutil
from pathlib import Path
import urllib.request as request
def build():
    source=OUT/'external'
    to=dest/'reference-asr'
    to.mkdir(exist_ok=True)
    path=source/'sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8'
    for n in ['encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt','README.md']:
        copy(path/n,to/n)
    for w in sorted((source/'wheels').glob('sherpa_onnx*.whl')):
        project='sherpa-onnx-core' if 'core' in w.name else 'sherpa-onnx'
        info=source/'wheels'/(project+'.json')
        if not info.exists():
            with request.urlopen(f'https://pypi.org/pypi/{project}/2.0.4/json',timeout=30) as f:m=json.load(f)
            item=next(x for x in m['urls'] if x['filename']==w.name)
            info.write_text(json.dumps(item,indent=2),'utf8')
        if sha(w)!=json.loads(info.read_text('utf8'))['digests']['sha256']:raise ValueError('wheel digest mismatch')
        with zipfile.ZipFile(w) as a:
            for n in a.namelist():
                if n.startswith('sherpa_onnx/') and n.endswith(('.py','.pyd','.dll')):
                    src=source/'sherpa-py'/n
                    if src.read_bytes()!=a.read(n):raise ValueError('installed binary mismatch '+n)
                    copy(src,to/n)
                if n.endswith('licenses/LICENSE'):(to/('LICENSE-'+project+'.txt')).write_bytes(a.read(n))
    data={p.relative_to(to).as_posix():sha(p) for p in sorted(to.rglob('*')) if p.is_file() and p.name!='inventory.json' and p.suffix!='.pyc'}
    (to/'inventory.json').write_text(json.dumps(data,indent=2),'utf8')
    root=sha(to/'inventory.json')
    code="""# Built by export_asr.py. Uses only the local int8 files.
import os,sys,re,hashlib,json
from pathlib import Path
E=Path(__file__).resolve().parent/'reference-asr'
ROOT='"""+root+"""'
def digest(path):
    with path.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def verify_asr():
    if digest(E/'inventory.json')!=ROOT:raise ValueError('Reference ASR inventory changed')
    hashes=json.loads((E/'inventory.json').read_text('utf8'))
    for path,expected in hashes.items():
        if digest(E/path)!=expected:raise ValueError('Reference ASR file changed: '+path)
    return len(hashes)
"""
    sub=definitions('asr_models.py',['tokens','make','word_chunks','Parakeet'])
    sub=sub.replace("sys.path.insert(0,str(E/'sherpa-py'))","verify_asr()\n        sys.path.insert(0,str(E))")
    sub=sub.replace("path=E/'sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8'","path=E")
    (dest/'recognizer.py').write_text(code+'\n'+sub+'\n','utf8')
    print('verified shipping assets',len(data),round(sum((to/n).stat().st_size for n in data)/1e6,2),root,flush=True)
if __name__=='__main__':build()
