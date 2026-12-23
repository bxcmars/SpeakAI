"""Read selected annotated L2-ARCTIC releases. Source mirror and archives pinned. R003 only."""
from frames import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import PurePosixPath
import sys,io,re,zipfile
sys.path.insert(0,str(ROOT/'experiments/pronunciation'))
from fetch_l2arctic_pilot import RangeFile,REPOSITORY,REVISION
from urllib.request import urlopen
DIR=OUT/'external/l2arctic'
DIR.mkdir(parents=True,exist_ok=True)
GROUPS={'Arabic':'ABA SKA YBAA ZHAA','Mandarin':'BWC LXC TXHC NCC','Hindi':'ASI SVBI RRBI TNI',
        'Korean':'HKK HJK YKWK YDCK','Spanish':'ERMS MBMPS EBVS NJS','Vietnamese':'HQTV PNV TLV THV'}
INFO={s:(name,'MF'[i%2],'train' if i<2 else 'holdout') for name,row in GROUPS.items() for i,s in enumerate(row.split())}
def get_sources():
    snapshot=DIR/'source.json'
    if not snapshot.exists():
        with urlopen(REPOSITORY.replace('/datasets/','/api/datasets/')+'/revision/'+REVISION+'?blobs=true',timeout=25) as q:
            snapshot.write_text(json.dumps(json.load(q),indent=2),'utf8')
    source=json.loads(snapshot.read_text('utf8'))
    assert source['sha']==REVISION=='cc02fd37197966e5de11ad737f7affd577c61992'
    for f in ['PROMPTS','LICENSE','README.original.md']:
        meta=next(t for t in source['siblings'] if t['rfilename']==f)
        p=DIR/f
        if not p.exists():
            with urlopen(f'{REPOSITORY}/resolve/{REVISION}/{f}',timeout=30) as q: raw=q.read()
        else:raw=p.read_bytes()
        assert len(raw)==meta['size']
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==meta['blobId']
        if not p.exists():p.write_bytes(raw)
def open_archive(s):
    uri=f'{REPOSITORY}/resolve/{REVISION}/{s}.zip'
    a=RangeFile(uri)
    h=zipfile.ZipFile(a)
    m=next(t for t in json.loads((DIR/'source.json').read_text('utf8'))['siblings'] if t['rfilename']==s+'.zip')
    assert a.byte_count==m['size']
    return a,h
def listing(s):
    p=DIR/(s+'-list.json')
    if p.exists():return json.loads(p.read_text('utf8'))
    f,h=open_archive(s)
    paths=[PurePosixPath(z) for z in h.namelist()]
    names=sorted({t.stem for t in paths if t.parent.name=='annotation' and t.suffix=='.TextGrid' and re.fullmatch('arctic_[ab][0-9]{4}',t.stem)})
    assert len(names)>80,(s,len(names))
    p.write_text(json.dumps(names,indent=1),'utf8')
    print(s,len(names),f.transferred,flush=True)
    h.close()
    return names
def inspect_archives():
    get_sources()
    with ThreadPoolExecutor(max_workers=5) as pool:
        common=set.intersection(*[set(z) for z in pool.map(listing,INFO)])
    print(len(common),'shared',sorted(common)[:10])
if __name__=='__main__' and sys.argv[1]=='inventory':inspect_archives()

def norm(t):
    from align import words
    return ' '.join(words(t))
def select():
    from align import words,ref
    from corpus import load_rows
    common=set.intersection(*[set(json.loads((DIR/(s+'-list.json')).read_text())) for s in INFO])
    exclude={norm(z['reference']) for z in load_rows()}
    for path in (DATA/'public').glob('l2-arctic-*/manifest.json'):
        exclude.update(norm((path.parent/r['text_path']).read_text('utf-8-sig')) for r in json.loads(path.read_text('utf8'))['cases'])
    opts=[]
    for k,t in re.findall(r'\(\s*(arctic_[ab]\d{4})\s+"(.*)"\s*\)',(DIR/'PROMPTS').read_text('utf8')):
        if k in common and 4<=len(words(t))<=10 and not re.search('[^a-zA-Z ’\\\'.,?!;:"-]|[.!?].*[a-zA-Z]',t) and not ref(t)[2] and norm(t) not in exclude:
            opts.append((k,t))
    opts.sort(key=lambda x:hashlib.sha256(('SpeakAI R003 L2 20261217 '+x[0]).encode()).hexdigest())
    print('eligible',len(opts),flush=True)
    assert len(opts)>=20
    n=min(14,len(opts)//2)
    chosen={'train':dict(opts[:n]),'holdout':dict(opts[n:2*n])}
    assert set(map(norm,chosen['train'].values())).isdisjoint(map(norm,chosen['holdout'].values()))
    reserve={'selection':chosen,'speakers':INFO,'revision':REVISION,'role':'external phonetic audit + blind listening only; no pipeline fitting'}
    text=json.dumps(reserve,indent=2)
    p=DIR/'locked.json'
    if p.exists():assert p.read_text('utf8')==text
    else:p.write_text(text,'utf8')
    return chosen
if __name__=='__main__' and sys.argv[1]=='select':select()

def extract(s):
    selected=json.loads((DIR/'locked.json').read_text('utf8'))
    lng,sex,partition=INFO[s]
    dest=DIR/'corpus'/s
    dest.mkdir(parents=True,exist_ok=True)
    receipt=dest/'files.json'
    if receipt.exists():return json.loads(receipt.read_text('utf8'))
    total=0
    parts=[]
    for attempt in range(4):
        try:
            a,h=open_archive(s)
            paths={(p.parent.name,p.name):v for v in h.namelist() if not v.startswith('__MACOSX/') for p in (PurePosixPath(v),)}
            rows=[]
            for k,t in selected['selection'][partition].items():
                row=dict(id=s+'_'+k,prompt=k,speaker=s,group=partition,l1=lng,category=sex)
                for sub,ext in [('transcript','.txt'),('wav','.wav'),('annotation','.TextGrid')]:
                    fname=k+ext
                    f=dest/fname
                    info=h.getinfo(paths[sub,fname])
                    assert info.file_size<=3_000_000
                    a.prefetch=min(info.compress_size+512,1_999_999)
                    data=f.read_bytes() if f.exists() else h.read(info)
                    assert (len(data),zipfile.crc32(data))==(info.file_size,info.CRC)
                    if not f.exists():f.write_bytes(data)
                    row[sub+'_sha']=hashlib.sha256(data).hexdigest()
                    if sub=='transcript':
                        row['text']=data.decode('utf-8-sig').strip()
                        if norm(row['text'])!=norm(t):print('transcript difference',s,k,flush=True)
                rows.append(row)
            h.close()
            receipt.write_text(json.dumps(rows,indent=2),'utf8')
            print(s,len(rows),a.transferred,flush=True)
            return rows
        except (ValueError,OSError,zipfile.BadZipFile) as err:
            print(s,attempt,str(err)[:100],flush=True)
            if attempt==3:raise
            time.sleep(3+attempt*4)
def get_corpus():
    with ThreadPoolExecutor(max_workers=6) as pool:
        results=[r for part in pool.map(extract,INFO) for r in part]
    assert len(set(z['wav_sha'] for z in results))==len(results)
    (DIR/'corpus.json').write_text(json.dumps(results,indent=1),'utf8')
    print('acquired',len(results),flush=True)
if __name__=='__main__' and sys.argv[1]=='download':get_corpus()
