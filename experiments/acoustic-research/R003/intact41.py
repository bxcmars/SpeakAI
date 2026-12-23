"""Only fill the 12 missing R003.40 development readings. No evaluation-set reruns."""
from final40 import freeze, D, Reader, validate, digest, atomic, torch
import json,time
C=D/'scope41'/'development'
def main():
    cfg=freeze()['config'];C.mkdir(exist_ok=True,parents=True)
    assert digest(D/'edited.json')==cfg['datasets']['edited']
    rows=[e for e in json.loads((D/'edited.json').read_text('utf8')) if e['kind']=='intact' and e['group']=='train']
    assert len(rows)==12
    reader=None;start=time.time()
    for e in rows:
        path=C/(e['key']+'.json')
        assert digest(D/e['audio'])==e['sha']
        if not path.exists():
            if reader is None:reader=Reader('cuda')
            r=reader.read(D/e['audio'],e['text'])
            validate(r);atomic(path,r)
        else:r=json.loads(path.read_text('utf8'))
        assert r['code']==cfg['versions'] and r['wave_sha256']==e['sha'] and r['device']=='cuda'
        print(e['key'],r['overview']['acoustic_words'],round(time.time()-start,1),flush=True)
    if reader:print('GPU MiB',round(torch.cuda.max_memory_allocated()/2**20,1))
if __name__=='__main__':main()
