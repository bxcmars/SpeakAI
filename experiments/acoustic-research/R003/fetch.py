"""Public, revision-pinned files only. Verify Hub LFS digests or Git object IDs."""
from pathlib import Path
import json,hashlib,sys,urllib.request,time
E=Path(__file__).resolve().parent/'external'
def fetch(name,files,rev='main'):
    out=E/name.split('/')[-1]
    out.mkdir(parents=True,exist_ok=True)
    snapshot=out/'source.json'
    if snapshot.exists(): meta=json.loads(snapshot.read_text('utf8'))
    else:
        with urllib.request.urlopen('https://huggingface.co/api/models/'+name+'/revision/'+rev+'?blobs=true',timeout=30) as r:meta=json.load(r)
        snapshot.write_text(json.dumps(meta,indent=2),'utf8')
    print(name,meta['sha'],flush=True)
    for item in files:
        info=next(z for z in meta['siblings'] if z['rfilename']==item)
        dest=out/item
        tmp=out/(item+'.pending')
        for i in range(3):
            try:
                if not dest.is_file():
                    with urllib.request.urlopen('https://huggingface.co/'+name+'/resolve/'+meta['sha']+'/'+item+'?download=true',timeout=120) as r, tmp.open('wb') as w:
                        while buf:=r.read(1024*1024):w.write(buf)
                check=dest if dest.exists() else tmp
                assert check.stat().st_size==info['size'],check.stat().st_size
                with check.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
                if 'lfs' in info:assert h==info['lfs']['sha256']
                else:assert hashlib.sha1(b'blob '+str(info['size']).encode()+b'\0'+check.read_bytes()).hexdigest()==info['blobId']
                if check!=dest:tmp.replace(dest)
                print(item,info['size'],h,flush=True)
                break
            except Exception as e:
                print(type(e).__name__,str(e)[:100],flush=True)
                if i==2:raise
                time.sleep(2)
if __name__=='__main__':fetch(sys.argv[1],sys.argv[2:])
