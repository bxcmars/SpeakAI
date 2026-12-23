"""Read only public data from fixed study URLs. No personal or local IDs in requests."""
from frames import OUT,sha,json
import requests,sys,re,time
from pathlib import Path
from urllib.parse import urlparse
D=OUT/'external'/'passage-saa'
REV='85df50b335c778028cbe83a7d648e073dd138c5b'
G='https://raw.githubusercontent.com/Bartelds/neural-acoustic-distance/'+REV+'/'
def get(url,dest,required=False):
    if not dest.exists():
        a=requests.get(url,timeout=40)
        if a.status_code!=200:
            print(url,a.status_code,flush=True)
            if required:a.raise_for_status()
            return
        dest.parent.mkdir(exist_ok=True,parents=True)
        dest.write_bytes(a.content)
    print(dest.name,dest.stat().st_size,sha(dest)[:10],flush=True)
    return dest.read_text('utf8')
def collect():
    for p in ['fairseq/resources/us_ratings.csv','lists/us_ref.txt','lists/us_tgt.txt','wav/wav-ids.txt']:
        v=get(G+p,D/Path(p).name,True)
        print(len(v.splitlines()),v[:95],flush=True)
    for node in ['yh23d','e2j5y']:
        try:
            meta=get(f'https://api.osf.io/v2/nodes/{node}/files/osfstorage/?page[size]=100',D/(node+'.json'))
            if meta:
                m=json.loads(meta)
                print(m.get('links'),[(row['attributes']['name'],row['attributes'].get('size')) for row in m['data'][:12]],flush=True)
        except Exception as e:print(type(e).__name__,str(e)[:140],flush=True)
    data=get('https://accent.gmu.edu/download/',D/'download.html')
    if data:print(re.findall(r'https://osf.io/[0-9a-z]+',data))
if __name__=='__main__':collect()
