"""Collect only audio for the published SAA list with OSF metadata SHA-256 checks."""
from archive_index import D,targets,sha,json,time,re,requests
from concurrent.futures import ThreadPoolExecutor
import hashlib
def records(fmt):
    index=json.loads((D/(fmt+'_index.json')).read_text('utf8'))
    target=[z['name'] for z in targets()]
    for k in target:
        if fmt=='mp3' and (D/'audio'/(k+'.flac')).exists():continue
        name=k+'.'+fmt
        if name in index:
            size,checksum,url=index[name]
            assert re.fullmatch(r'https://osf.io/download/[a-z0-9]+/',url),url
            assert re.fullmatch('[a-f0-9]{64}',checksum)
            yield name,int(size),checksum,url
def one(row):
    name,size,digest,url=row
    target=D/'audio'/name
    if target.is_file():
        assert target.stat().st_size==size and sha(target)==digest
        return 'verified'
    for i in range(4):
        try:
            r=requests.get(url,timeout=60)
            if r.status_code in [429,503]:
                time.sleep(min(100,max(20,int(r.headers.get('Retry-After','45')))))
                continue
            r.raise_for_status()
            data=r.content
            if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:raise ValueError('INVALID_DIGEST')
            with target.open('xb') as stream:stream.write(data)
            time.sleep(.5)
            return 'downloaded'
        except (requests.exceptions.RequestException,ValueError) as exc:
            if i==3:return type(exc).__name__+' '+str(exc)[:60]
            time.sleep(2**i)
    return 'unavailable'
def fetch(fmt,limit):
    import collections
    (D/'audio').mkdir(exist_ok=True,parents=True)
    items=list(records(fmt))[:limit]
    print(fmt,len(items),sum(z[1] for z in items),flush=True)
    count=collections.Counter()
    tic=time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,info in enumerate(pool.map(one,items),1):
            count[info]+=1
            if i<4 or i%10==0:print(i,round(time.perf_counter()-tic,1),count,flush=True)
    print('finished',count,flush=True)
if __name__=='__main__':
    import sys
    fetch(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 500)
