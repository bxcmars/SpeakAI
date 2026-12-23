"""Keep a verifiable copy of the official Silero VAD ONNX and license without installing the wheel."""
from frames import *
from urllib.request import urlopen
import zipfile
def get():
    dst=OUT/'external/silero-6.3'
    dst.mkdir(parents=True,exist_ok=True)
    digest='4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90'
    name='silero_vad-6.3-py3-none-any.whl'
    wheel=dst/name
    if not wheel.exists():
        with urlopen('https://pypi.org/pypi/silero-vad/6.3/json',timeout=20) as req: r=json.load(req)
        info=next(f for f in r['urls'] if f['filename']==name)
        assert info['digests']['sha256']==digest
        (dst/'pypi.json').write_text(json.dumps(info,indent=2),'utf8')
        with urlopen(info['url'],timeout=90) as req:b=req.read()
        assert hashlib.sha256(b).hexdigest()==digest
        wheel.write_bytes(b)
    assert sha(wheel)==digest
    with zipfile.ZipFile(wheel) as z:
        for p in z.namelist():
            if Path(p).name in ['silero_vad.onnx','LICENSE','LICENSE.md','LICENSE.txt','utils_vad.py']:
                data=z.read(p)
                target=dst/Path(p).name
                target.write_bytes(data)
                print(p,len(data),sha(target))
if __name__=='__main__':get()
