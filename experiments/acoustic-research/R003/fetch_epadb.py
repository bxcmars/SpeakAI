"""Verify EpaDB members against Git objects; never run third-party code or unpack blind paths."""
from frames import *
from urllib.request import Request,urlopen
from collections import Counter
from pathlib import PurePosixPath
import sys,zipfile,re
D=OUT/'external/epadb'
D.mkdir(exist_ok=True,parents=True)
REV='c697e2994d227e8fd7d48bc014e12777a0292424'
REPO='donggangj/EpaDB'
def request(url):
    return urlopen(Request(url,headers={'User-Agent':'SpeakAI-independent-research'}),timeout=90)
def tree():
    dest=D/'tree.json'
    if not dest.exists():
        with request(f'https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1') as s:r=json.load(s)
        assert not r['truncated'] and r['sha']==REV
        dest.write_text(json.dumps(r),'utf8')
    return {v['path']:v for v in json.loads(dest.read_text('utf8'))['tree'] if v['type']=='blob'}
def get():
    target=D/(REV+'.zip')
    if target.exists():
        assert zipfile.is_zipfile(target)
        return target
    tmp=target.with_suffix('.partial')
    for attempt in range(3):
        try:
            with request(f'https://codeload.github.com/{REPO}/zip/{REV}') as s,tmp.open('wb') as w:
                n=0
                while b:=s.read(1024*1024):
                    w.write(b)
                    n+=1
                    if n%50==0:print(n,'MiB',flush=True)
            assert zipfile.is_zipfile(tmp)
            tmp.replace(target)
            print(target.stat().st_size,sha(target),flush=True)
            return target
        except (OSError,AssertionError) as e:
            print('retry',attempt,str(e)[:90],flush=True)
            if attempt==2:raise
            time.sleep(2**attempt)
def verify(archive,items):
    cnt=Counter()
    identity={}
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            if m.is_dir():continue
            name=m.filename.split('/',1)[1]
            p=PurePosixPath(name)
            if p.suffix.lower() not in ('.wav','.lab','.textgrid','.md','.txt','.pdf','.csv','.tsv','.json'):continue
            info=items[name]
            assert m.file_size==info['size']<=50_000_000
            b=z.read(m)
            assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==info['sha'],name
            identity[name]=hashlib.sha256(b).hexdigest()
            cnt[p.parent.name if '.textgrid'==p.suffix.lower() else p.suffix.lower()]+=1
    (D/'verified.json').write_text(json.dumps(identity),'utf8')
    print('verified',cnt)
if __name__=='__main__':
    if 'inventory' in sys.argv:
        info=tree();print(len(info),sum(n['size'] for n in info.values()),Counter(PurePosixPath(k).suffix for k in info).most_common(12))
        for key in ('annotations_1','annotations_2','waveforms'):
            z=[k for k in info if '/'+key+'/' in k]
            print(key,len(z),z[:2],z[-2:])
        print([k for k in info if k.count('/')<=1][:22])
    elif 'download' in sys.argv:verify(get(),tree())

def sample():
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import quote
    DATA=tree()
    key=next(k for k in DATA if 'annotations_2/' in k and k.endswith('.TextGrid'))
    def one(name):
        p=D/('sample-'+PurePosixPath(name).parent.name+'-'+name.split('/')[-1])
        if not p.exists():
            with request(f'https://raw.githubusercontent.com/{REPO}/{REV}/'+quote(name)) as r:b=r.read()
            assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==DATA[name]['sha']
            p.write_bytes(b)
        return p
    files=[key,key.replace('_2/','_1/'),'train/reference_transcriptions.txt','readme.md','EpaDB - Paper.pdf']
    with ThreadPoolExecutor(5) as pool:
        for f in pool.map(one,files):print(f.name,f.stat().st_size)
if __name__=='__main__' and 'sample' in sys.argv:sample()
