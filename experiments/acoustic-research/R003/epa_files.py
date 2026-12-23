"""Rebuild verified subsets from an interrupted ZIP stream or immutable individual GitHub objects."""
from fetch_epadb import *
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import mmap,struct,zlib,collections
CACHE=D/'materials'
PAT=r'(test|train)/spkr\d+/(waveforms|transcriptions|annotations_[12])/spkr\d+_\d+\.(?:wav|lab|TextGrid)'
FILES=tree()
def valid(name,raw):
    info=FILES[name]
    return len(raw)==info['size'] and hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==info['sha']
def recover(path):
    count=Counter()
    with open(path,'rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as source:
        last=0
        while True:
            h=source.find(b'PK\x03\x04',last)
            if h<0 or h+30>=len(source):break
            last=h+4
            flags,method=struct.unpack_from('<HH',source,h+6)
            size,extra=struct.unpack_from('<HH',source,h+26)
            path=source[h+30:h+30+size].decode('utf8','ignore')
            if not path.startswith('EpaDB-'+REV+'/'):continue
            k=path.split('/',1)[1]
            if not re.fullmatch(PAT,k):continue
            n=FILES[k]['size']
            assert n<5_000_000 and 0<=method<=8
            s=h+30+size+extra
            if method==8:
                stream=zlib.decompressobj(-15)
                raw=stream.decompress(source[s:s+n+4096],n+1)
                if not stream.eof:continue
            elif method==0:raw=source[s:s+n]
            else:raise ValueError(method)
            assert valid(k,raw),k
            t=CACHE/k
            t.parent.mkdir(exist_ok=True,parents=True)
            if not t.exists():t.write_bytes(raw)
            count[(k.split('/')[0],t.suffix)]+=1
    print('recovered',count)
def load(k):
    assert re.fullmatch(PAT,k),k
    if k not in FILES:return None
    target=CACHE/k
    if target.exists():
        raw=target.read_bytes()
        if not valid(k,raw):raise ValueError('file digest mismatch '+k)
        return raw
    target.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(5):
        try:
            with request(f'https://raw.githubusercontent.com/{REPO}/{REV}/'+quote(k)) as x:raw=x.read()
            if not valid(k,raw):raise ValueError(k)
            target.write_bytes(raw)
            return raw
        except (OSError,ValueError):
            if attempt==4:raise
            time.sleep(.8*2**attempt)
def twin_keys():
    keys=[]
    for name in FILES:
        if re.fullmatch(PAT,name) and '/annotations_2/' in name:
            base=name.split('/annotations_2/')[0]
            item=PurePosixPath(name).stem
            keys.extend([name,name.replace('annotations_2','annotations_1'),base+'/waveforms/'+item+'.wav',base+'/transcriptions/'+item+'.lab'])
    return sorted(set(keys))
def fetch_twins():
    keys=twin_keys()
    total=0
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i,r in enumerate(pool.map(load,keys),1):
            total+=r is not None
            if i%100==0:print(i,total,flush=True)
    print(len(keys),total)
if __name__=='__main__':
    if sys.argv[1]=='recover':recover(D/'prefix.tmp')
    if sys.argv[1]=='twins':fetch_twins()
