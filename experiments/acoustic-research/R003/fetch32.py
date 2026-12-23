"""Fixed external research download. No credentials, uploads, model imports, or third-party code execution."""
from frames import *
import urllib.request,sys,re,concurrent.futures
D=OUT/'external/phoneticxeus'
assert sha(D/'source.json')=='1cf699ab668c505822028c2eec9edea8312731b202ecf00fa454aeffd6801f68'
M=json.loads((D/'source.json').read_text('utf8'))
REV=M['sha'];S={z['rfilename']:z for z in M['siblings']}
assert REV=='ed64f14aeb0e903a80a825cf67a079aa8f93d3ac'
def acquire(k):
    assert re.fullmatch(r'[a-zA-Z0-9_./-]+',k) and k in S
    p=D/k;size=S[k]['size']
    assert D.resolve() in p.resolve().parents and p.suffix!='.pt'
    def valid(z):
        if not z.exists() or z.stat().st_size!=size:return False
        if k=='model.safetensors':return sha(z)==S[k]['lfs']['sha256']
        return hashlib.sha1(b'blob '+str(size).encode()+b'\0'+z.read_bytes()).hexdigest()==S[k]['blobId']
    if valid(p):return
    if p.exists():raise ValueError(k+' already exists but differs')
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.partial');start=time.perf_counter()
    if not size:tmp.write_bytes(b'')
    for attempt in range(5):
        n=tmp.stat().st_size if tmp.exists() else 0
        if n==size:break
        assert n<size
        try:
            url='https://huggingface.co/changelinglab/PhoneticXeus/resolve/'+REV+'/'+k+'?download=true'
            headers={'User-Agent':'SpeakAI-local-acoustic-research','Accept-Encoding':'identity'}
            if n:headers['Range']='bytes='+str(n)+'-'
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=50) as r:
                if n and (r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {n}-')):raise OSError('resume unsupported')
                with tmp.open('ab') as f:
                    while n<size:
                        b=r.read(min(size-n,2**20))
                        if not b:break
                        f.write(b);n+=len(b)
                        if k=='model.safetensors' and (n//2**20)%128==0:print(n//2**20,'MiB',round(time.perf_counter()-start,1),flush=True)
        except OSError as e:
            print('retry',k,str(e)[:75],flush=True)
            time.sleep(.5*2**attempt)
    if not valid(tmp):raise ValueError('size or hash mismatch '+k)
    tmp.replace(p)
    if size>1000000:print('verified',k,size,sha(p),flush=True)
if __name__=='__main__':
    small=[k for k in S if k.endswith(('.json','.py','.yaml','.md','.log'))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files=list(pool.map(acquire,small))
    print('verified metadata and source files',len(small),flush=True)
    if 'weights' in sys.argv:acquire('model.safetensors')
