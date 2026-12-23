"""Authenticated-by-digest streaming into the existing approved directory, with bounded resume."""
from acquire import *
import requests
def stream(key,name):
    d,h,files=info(key)
    item=files[name]
    n=item['size']
    target=d/name
    tmp=d/(name+'.partial')
    if target.exists():
        if not check(target,item):raise ValueError('bad target')
        print('ok',name,flush=True);return
    url='https://huggingface.co/'+CAT[key]+'/resolve/'+h+'/'+name
    s=requests.Session()
    s.headers.update({'Accept-Encoding':'identity','User-Agent':'SpeakAI-offline-evaluation/1.0'})
    fails=0
    while not tmp.exists() or tmp.stat().st_size<n:
        size=tmp.stat().st_size if tmp.exists() else 0
        if size>=n:raise ValueError('unexpected size')
        hi=n-1
        now=time.monotonic()
        try:
            with s.get(url+('?download=true' if fails%2 else ''),headers={'Range':f'bytes={size}-{hi}'},stream=True,timeout=(15,55)) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {size}-{hi}/{n}':
                    raise ValueError(f"range {r.status_code} "+str(r.headers.get('Content-Range')))
                assert (tmp.stat().st_size if tmp.exists() else 0)==size
                with tmp.open('ab') as f:
                    for b in r.iter_content(2**20):
                        f.write(b)
                        if f.tell()//(64*2**20)>(f.tell()-len(b))//(64*2**20):
                            print(key,round(100*f.tell()/n,2),'%',round((f.tell()-size)/2**20/(time.monotonic()-now),1),'MiB/s',flush=True)
            fails=0
        except (requests.RequestException,ValueError) as e:
            pos=tmp.stat().st_size if tmp.exists() else 0
            fails=0 if size<pos else fails+1
            print(key,round(100*pos/n,2),type(e).__name__,fails,flush=True)
            if fails>=25:raise RuntimeError('Connection consistently failed')
            time.sleep(1+min(8,fails))
    if not check(tmp,item):raise ValueError('digest mismatch')
    tmp.replace(target)
    print('verified',name,sha(target),flush=True)
if __name__=='__main__':stream(*sys.argv[1:])
