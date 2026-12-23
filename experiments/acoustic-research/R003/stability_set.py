"""Fixed independent of all predictions, equal counts by expert stratum. Rejections stay in."""
from corpus import *
def choose():
    def priority(r):
        return hashlib.sha256(('2026-repeat-'+r['id']).encode()).digest()
    pool=sorted([r for r in load_rows() if r['part']=='test'],key=priority)
    total=[];seen=set()
    for a,b in [(0,40),(40,60),(60,80),(80,101)]:
        count=0
        for row in pool:
            if not a<=row['y'][0]<b or row['speaker'] in seen:continue
            k=row['id']
            count+=1
            seen.add(row['speaker'])
            total.append(dict(id=k,wav=row['wav'],text=row['reference'],stratum=a,sha256=sha(DATA/row['wav'])))
            if count==12:break
        assert count==12
    assert len(total)==len(seen)==48
    out=OUT/'stability_set.json'
    content=json.dumps(total,indent=2).encode('utf8')
    if out.exists():assert out.read_bytes()==content
    else:out.write_bytes(content)
    print('set',len(total),sha(out))
if __name__=='__main__':choose()
