"""Verified, isolated wheel for research perturbations only."""
import hashlib,requests,zipfile,sys,json,platform
from pathlib import Path
root=Path(__file__).resolve().parent/'external'
name='praat_parselmouth-0.4.7-cp312-cp312-win_amd64.whl'
expected='7cfd6941a4e8dd1d8398260f1269a831b84e9f230b03c569993e144a20704f99'
f=root/'wheels'/name
d=root/'praat'
def get():
    assert sys.version_info[:2]==(3,12)
    if not f.is_file():
        meta=requests.get('https://pypi.org/pypi/praat-parselmouth/0.4.7/json',timeout=30).json()
        file=next(x for x in meta['urls'] if x['filename']==name)
        assert file['digests']['sha256']==expected and file['url'].startswith('https://files.pythonhosted.org/')
        blob=requests.get(file['url'],timeout=90)
        blob.raise_for_status()
        assert hashlib.sha256(blob.content).hexdigest()==expected
        f.parent.mkdir(exist_ok=True,parents=True)
        f.write_bytes(blob.content)
        f.with_suffix('.json').write_text(json.dumps(file,indent=2),'utf8')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==expected
    d.mkdir(exist_ok=True)
    with zipfile.ZipFile(f) as z:
        for k in z.namelist():
            if k.lower().endswith('.pyd') or 'license' in k.lower() or k.endswith('METADATA'):
                (d/Path(k).name).write_bytes(z.read(k))
    sys.path.insert(0,str(d))
    import parselmouth as pm
    print(pm.__version__,pm.PRAAT_VERSION,platform.platform(), list(p.name for p in d.iterdir()))
if __name__=='__main__':get()
