"""Immutable public model fetch with a resumable range mode and full object hash checks."""
from frames import *
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen,Request
import re,sys
CAT={'para':'csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8','med':'Systran/faster-whisper-medium.en',
     'distil':'distil-whisper/distil-large-v3.5-ct2','large':'microsoft/wavlm-large','hlarge':'facebook/hubert-large-ll60k',
     'small':'Systran/faster-whisper-small.en','robust':'facebook/wav2vec2-large-robust-ft-libri-960h','bert':'facebook/w2v-bert-2.0'}
def info(key):
    model=CAT[key];d=OUT/'external'/model.split('/')[-1]
    d.mkdir(exist_ok=True,parents=True)
    meta=d/'source.json'
    if not meta.exists():
        with urlopen('https://huggingface.co/api/models/'+model+'/revision/main?blobs=true',timeout=22) as f:m=json.load(f)
        meta.write_text(json.dumps(m,indent=2),'utf8')
    m=json.loads(meta.read_text('utf8'))
    return d,m['sha'],{z['rfilename']:z for z in m['siblings']}
def inventory(key):
    try:
        d,h,data=info(key)
        print(key,h,[(k,v.get('size',-1)) for k,v in data.items() if '/' not in k and len(k)<64],flush=True)
    except Exception as e:print(key,str(e),flush=True)
def check(target,x):
    if not target.is_file() or target.stat().st_size!=x['size']:return False
    if 'lfs' in x:return sha(target)==x['lfs']['sha256']
    return hashlib.sha1(b'blob '+str(x['size']).encode()+b'\0'+target.read_bytes()).hexdigest()==x['blobId']
def download(key,name):
    d,h,data=info(key)
    item=data[name];n=item['size']
    if n>96*2**20:
        from range_stream import stream
        return stream(key,name)
    url='https://huggingface.co/'+CAT[key]+'/resolve/'+h+'/'+name+'?download=true'
    target=d/name
    if target.exists():
        if not check(target,item):raise ValueError(target)
        print('cached',key,name,n,flush=True);return
    tmp=d/(name+'.partial')
    chunk=32*2**20
    tries=0
    while True:
        size=tmp.stat().st_size if tmp.exists() else 0
        if size==n:break
        if size>n:raise ValueError('oversize')
        hi=min(n,size+chunk)-1
        headers={'Accept-Encoding':'identity'}
        if n>2*chunk:headers['Range']=f'bytes={size}-{hi}'
        try:
            q=Request(url,headers=headers)
            with urlopen(q,timeout=65) as f:
                if n>2*chunk:
                    part=f.headers.get('Content-Range')
                    if part!=f'bytes {size}-{hi}/{n}':raise ValueError('range mismatch '+str(part))
                    expected=hi+1-size
                else:expected=n
                b=f.read(expected+1)
                if len(b)!=expected:raise OSError('partial')
            with tmp.open('ab') as w:w.write(b)
            if n>chunk and (size//chunk)%4==0:print(key,name,round((size+len(b))/n*100,1),'%',flush=True)
            tries=0
        except Exception as e:
            print(key,name,size,str(e)[:80],flush=True)
            if tries>=10:raise
            time.sleep(min(2**tries,24));tries+=1
    if not check(tmp,item):raise ValueError('digest mismatch '+name)
    tmp.replace(target)
    print('verified',key,name,n,sha(target),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='inventory':
        with ThreadPoolExecutor(5) as p:list(p.map(inventory,sys.argv[2:] or CAT))
    else:
        for fn in sys.argv[2:]:download(sys.argv[1],fn)
