"""Resume verified fixed model in bounded parallel byte ranges. No downloads outside R003/external."""
from fetch32 import *
def main():
    m=S['model.safetensors'];L=m['size'];expected=m['lfs']['sha256']
    target=D/'model.safetensors'
    if target.exists():
        assert sha(target)==expected;print('already verified');return
    block=4194304
    original=D/'model.safetensors.partial'
    assert original.stat().st_size==61*block
    def name(j):return D/f'range_{j}.bin'
    def size(j):return min(L-block*j,block)
    def pull(j):
        path=name(j);part=path.with_suffix('.part');n=size(j)
        if path.is_file():
            assert path.stat().st_size==n;return j
        for attempt in range(5):
            offset=part.stat().st_size if part.exists() else 0
            if offset==n:part.replace(path);return j
            a=j*block+offset;b=j*block+n-1
            headers={'User-Agent':'SpeakAI-local-acoustic-research','Range':f'bytes={a}-{b}','Accept-Encoding':'identity'}
            try:
                source='https://huggingface.co/changelinglab/PhoneticXeus/resolve/'+REV+'/model.safetensors'
                with urllib.request.urlopen(urllib.request.Request(source,headers=headers),timeout=45) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b}/{L}':raise OSError('unexpected range')
                    with part.open('ab') as f:
                        left=n-offset
                        while left:
                            data=r.read(min(2**17,left))
                            if not data:break
                            left-=len(data);f.write(data)
                if part.stat().st_size==n:
                    part.replace(path);return j
            except OSError as e:
                print('retry',j,attempt,str(e)[:82],flush=True)
                if getattr(e,'code',0) in (403,429):time.sleep(15)
                time.sleep(1+attempt)
        raise RuntimeError(str(j))
    jobs=list(range(61,(L+block-1)//block))
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        todo=[pool.submit(pull,j) for j in jobs]
        for i,f in enumerate(concurrent.futures.as_completed(todo),1):
            f.result()
            if i<3 or i%16==0:print('blocks',i,'/',len(jobs),'seconds',round(time.perf_counter()-start,1),flush=True)
    temp=D/'joined.safetensors.tmp'
    with temp.open('wb') as out:
        for f in [original,*map(name,jobs)]:
            with f.open('rb') as src:
                while val:=src.read(block):out.write(val)
    assert temp.stat().st_size==L and sha(temp)==expected
    temp.replace(target)
    print('verified',L,expected,time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
