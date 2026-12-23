"""Normalize the EpaDB RIFF container length in a new derived file, never the sample bytes."""
from frames import *
from pathlib import Path
import struct
D=OUT/'external/epadb'
def normalized(p):
    name=Path(p).resolve().relative_to((D/'materials').resolve())
    a=Path(p).read_bytes()
    if not (a[:4]==b'RIFF' and a[8:16]==b'WAVEfmt ' and a[36:40]==b'data' and len(a)==44+struct.unpack_from('<I',a,40)[0]):
        raise ValueError('Unexpected data extent: '+str(name))
    n=struct.unpack_from('<I',a,4)[0]
    if n==len(a)-8: return Path(p)
    if n!=len(a)-12:raise ValueError('Unexpected RIFF length')
    dest=D/'wav-canonical'/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    raw=a[:4]+struct.pack('<I',len(a)-8)+a[8:]
    if not dest.exists():dest.write_bytes(raw)
    if dest.read_bytes()!=raw:raise ValueError('Unexpected rewrap discrepancy')
    with wave.open(str(dest)) as w:
        assert w.getnchannels()==1 and w.getsampwidth()==2 and w.readframes(w.getnframes())==a[44:]
    return dest
if __name__=='__main__':
    import json
    book=json.loads((OUT/'Independent-Review/assignment.json').read_text('utf8'))
    for r in book['rows']:
        p=D/'materials'/r['file']
        assert sha(p)==r['wav_sha256']
        normalized(p)
    print('Rewrapped with identical sample values:',len(book['rows']))
