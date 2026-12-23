"""RAVDESS. Fixed neutral intensity, non-singing, two genuine takes per speaker and item.
Livingstone & Russo 2018, https://zenodo.org/records/1188976 . CC BY-NC-SA 4.0."""
from frames import OUT,sha
import time,hashlib,zipfile,json,wave
D=OUT/'external/ravdess'
NAME='Audio_Speech_Actors_01-24.zip'
N=208468073
MD5='bc696df654c87fed845eb13823edef8a'
def fetch():
    import requests
    url1='https://zenodo.org/api/records/1188976/files/'+NAME+'/content'
    url2='https://zenodo.org/records/1188976/files/'+NAME+'?download=1'
    D.mkdir(parents=True,exist_ok=True)
    target=D/NAME
    tmp=D/(NAME+'.partial')
    if not target.exists():
        for i in range(10):
            b=tmp.stat().st_size if tmp.exists() else 0
            if b==N:break
            try:
                h={'Accept-Encoding':'identity'}
                if b:h['Range']=f'bytes={b}-'
                with requests.get([url1,url2][i%2],headers=h,stream=True,timeout=(15,55)) as r:
                    r.raise_for_status()
                    if b and (r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {b}-')):raise ValueError('resume mismatch')
                    with tmp.open('ab') as f:
                        for k in r.iter_content(2**20):
                            if f.tell()+len(k)>N:raise ValueError('remote length')
                            f.write(k)
                            if (f.tell()//(32*2**20))!=((f.tell()-len(k))//(32*2**20)):print(f.tell(),flush=True)
            except Exception as e:print('attempt',i,type(e).__name__,str(e)[:80],flush=True);time.sleep(2)
        with tmp.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==MD5
        tmp.replace(target)
    with target.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==MD5
    print('source',sha(target))
    rows=[]
    with zipfile.ZipFile(target) as z:
        for s in range(1,25):
            for j,t in enumerate(['Kids are talking by the door','Dogs are sitting by the door'],1):
                for rep in (1,2):
                    k=f'03-01-01-01-{j:02}-{rep:02}-{s:02}'
                    f=f'Actor_{s:02}/'+k+'.wav'
                    data=z.read(f)
                    d=D/(k+'.wav')
                    if not d.exists():d.write_bytes(data)
                    assert d.read_bytes()==data
                    with wave.open(str(d)) as w: fmt=[w.getframerate(),w.getsampwidth(),w.getnchannels()]
                    rows.append(dict(key=k,text=t,actor=s,statement=j,rep=rep,file=d.name,sha256=sha(d),format=fmt))
    assert len(set(x['sha256'] for x in rows))==len(rows)==96
    v=json.dumps(rows,indent=2).encode('utf8')
    p=D/'locked.json'
    if p.exists():assert p.read_bytes()==v
    else:p.write_bytes(v)
    print('locked',len(rows),sha(p),set(tuple(x['format']) for x in rows))
if __name__=='__main__':fetch()
