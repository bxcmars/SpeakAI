"""Read only SHA-checked annotated files of designated original EpaDB train holdout."""
from frames import *
from collections import Counter
from epa_files import FILES,valid,CACHE,D,REV
import mmap,struct,zlib,re
B=OUT/'model9'
EX=D/'hold27'
def split():
    keys={p.parent.parent.name for p in (CACHE/'train').glob('*/annotations_2/*.TextGrid')}
    speakers=sorted(keys,key=lambda k:hashlib.sha256(('EpaDB_R003'+k).encode()).hexdigest())
    assert len(speakers)==29
    tr=set(np.load(B/'epa.npz')['speaker'])
    assert len(tr)==17 and tr<=set(speakers[:19])
    assert not tr.intersection(speakers[19:])
    return set(speakers[19:])
def names(speakers):
    out={}
    for path in FILES:
        g=re.fullmatch(r'train/(spkr\d+)/labels/(spkr\d+_\d+)\.csv',path)
        if not g or g[1] not in speakers:continue
        s,k=g[1],g[2]
        assert k.startswith(s+'_')
        parts=[path,f'train/{s}/waveforms/{k}.wav',f'train/{s}/transcriptions/{k}.lab']
        if all(p in FILES for p in parts):out[k]=parts
    return out
def locate(k):
    for d in [CACHE,EX]:
        p=d/k
        if p.exists():
            assert valid(k,p.read_bytes()),k
            return p
def recovered(src,keys):
    rawdata={}
    with src.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as a:
        pos=0
        while True:
            start=a.find(b'PK\x03\x04',pos)
            if start<0 or start+30>=len(a):break
            pos=start+4
            flags,method=struct.unpack_from('<HH',a,start+6)
            plen,xlen=struct.unpack_from('<HH',a,start+26)
            prefix='EpaDB-'+REV+'/'
            raw=a[start+30:start+30+plen].decode('utf8','ignore')
            if not raw.startswith(prefix) or raw[len(prefix):] not in keys:continue
            k=raw[len(prefix):];expected=FILES[k]['size'];off=start+30+plen+xlen
            assert expected<5_000_000
            if method==0:data=a[off:off+expected]
            elif method==8:
                d=zlib.decompressobj(-15)
                data=d.decompress(a[off:off+expected+4096],expected+1)
                if not d.eof:continue
            else:raise ValueError('unsupported ZIP method')
            if len(data)<expected:continue
            assert valid(k,data)
            path=EX/k
            assert EX.resolve() in path.resolve().parents
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                tmp=path.with_suffix('.partial')
                tmp.write_bytes(data)
                tmp.replace(path)
            assert valid(k,path.read_bytes())
            rawdata[k]=1
    return set(rawdata)
def material():
    sp=split()
    keys=names(sp)
    allkeys={k for parts in keys.values() for k in parts}
    found={k for k in allkeys if locate(k)}
    print('before',len(keys),Counter(k.split('/')[2] for k in found),flush=True)
    for src in [D/'prefix.tmp',D/(REV+'.partial')]:
        add=recovered(src,allkeys-found)
        found.update(add)
        print(src.name,Counter(k.split('/')[2] for k in add),flush=True)
    ids=[k for k,paths in sorted(keys.items()) if set(paths)<=found]
    used=Counter(k.split('_')[0] for k in ids)
    items=[dict(id=k,paths=keys[k]) for k in ids]
    print('matching pairs',len(ids),'of',len(keys),'speakers',len(used),'of',len(sp),list(used.values()),flush=True)
    report=dict(rev=REV,n_allowed=len(keys),speakers_allowed=len(sp),speakers_available=len(used),available=len(ids),by_speaker=used,
      missing=sorted(allkeys-found),items=items,c0=sha(B/'events25_c0.npz'),c12=sha(B/'events25_c12.npz'))
    assert report['c0']=='0b63e32acb1adc2eb6e6b0deed09a6c3b05f0282e956823c24ce737f86056dd6'
    assert report['c12']=='b6e10e3f489a1ad3c57cb7048589ed44917bced94ac8753e6132523a2236d82a'
    p=B/'hold27_inventory.json'
    if p.exists():assert json.loads(p.read_text('utf8'))==report
    else:p.write_text(json.dumps(report,indent=2),'utf8')
    print('locked',sha(p),flush=True)
if __name__=='__main__':material()
