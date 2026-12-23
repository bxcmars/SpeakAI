"""Complete precisely the already-registered EpaDB holdout. Verify each response against a fixed Git tree."""
from hold27 import *
import sys,urllib.request,urllib.error,ssl,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
TARGET=D/'held-out-phone-27'
def catalog():
    p=B/'hold27_inventory.json'
    assert sha(p)=='91b6a1af1e9197b26e6a5846e58fb2949c8be24235b043d60d9e31cf400cd6a2'
    data=json.loads(p.read_text('utf8'))
    assert data['rev']==REV and len(data['missing'])==890 and sum(FILES[k]['size'] for k in data['missing'])==86064079
    return data
def loadpath(k):
    p=locate(k)
    if p is None:
        p=TARGET/k
        if not p.exists():return None
        assert valid(k,p.read_bytes())
    return p
def fetch(k):
    if not re.fullmatch('train/spkr[0-9]+/(labels|transcriptions|waveforms)/spkr[0-9]+_[0-9]+[.](wav|lab|csv)',k):raise ValueError(k)
    p=TARGET/k
    assert TARGET.resolve() in p.resolve().parents
    if loadpath(k) is not None:return 'existing'
    n=FILES[k]['size']
    assert n<4000000 and n>0
    for rep in range(3):
        try:
            url='https://raw.githubusercontent.com/donggangj/EpaDB/'+REV+'/'+k
            rq=urllib.request.Request(url,headers={'User-Agent':'SpeakAI-local-pronunciation-research/1.0'})
            with urllib.request.urlopen(rq,timeout=23) as r:raw=r.read(n+1)
            if not valid(k,raw):raise ValueError('unexpected content')
            p.parent.mkdir(exist_ok=True,parents=True)
            part=p.with_suffix('.partial')
            part.write_bytes(raw)
            assert valid(k,part.read_bytes())
            part.replace(p)
            return 'checked'
        except (OSError,ValueError) as e:
            if rep==2 or getattr(e,'code',0) in (403,404,429):
                return str(e)[:90]
            time.sleep(2**rep)
def run(count):
    config=catalog()
    pending=config['missing']
    allowed=set(k for parts in names(split()).values() for k in parts)
    assert set(pending)<=allowed
    if count>0:pending=pending[:count]
    info=Counter();start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as executor:
        for i,out in enumerate(executor.map(fetch,pending),1):
            info[out]+=1
            if i<=2 or i%75==0:print(i,dict(info),round(time.perf_counter()-start,2),flush=True)
            if i>=5 and (info['existing']+info['checked'])==0:
                executor.shutdown(wait=False,cancel_futures=True);break
    remain=[k for k in config['missing'] if loadpath(k) is None]
    print('remaining',len(remain),dict(info),'elapsed',round(time.perf_counter()-start,2),flush=True)
    if count<=0 and remain:sys.exit(1)
if __name__=='__main__':run(int(sys.argv[1]))
