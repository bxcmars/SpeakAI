"""Collect only the public read-sentences materials. Read-only HTTP. Do not retrieve unscripted or phone tasks."""
from ucla_public import *
from collections import Counter
def catalogue(folder,page):
    path=D/'listings'/f'{folder or "root"}-{page}.json'
    if path.exists():return json.loads(path.read_text('utf8'))
    for i in range(4):
        try:
            tree=listing(folder,page)
            group=next(v for k,v in tree.items() if k.endswith('/shared-folder'))
            rows=list(parts(group['items']))
            # No user/account data retained. Keep only official record names and public item identifiers.
            rows=[r for r in rows if not folder or re.fullmatch(r'\d+[ABC]_sentences\.(?:wav|TextGrid)',r['name'],re.I)]
            result=dict(page=page,reported=group['pageNumber'],pages=group['pageCount'],entries=rows)
            if int(group['pageNumber'])!=page:raise ValueError(('Unexpected page',page,group['pageNumber']))
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(json.dumps(result,indent=2),'utf8')
            return result
        except (requests.RequestException,ValueError,StopIteration) as e:
            if i==3:raise
            time.sleep(2**(i+1))
def getfolder(folder):
    start=catalogue(folder,1)
    count=start['pages']
    out=list(start['entries'])
    for page in range(2,int(count)+1):
        m=catalogue(folder,page)
        out.extend(m['entries'])
    assert all(v['download'] for v in out)
    assert len(out)==len({v['id'] for v in out})
    return out
def root():
    top=getfolder('')
    print('entries',len(top),Counter(t['type'] for t in top))
    print([(t['name'],t['id'],t['itemSize']) for t in top if t['type']!='folder'])
    print([v['name'] for v in top if not re.fullmatch('[0-9]{1,3}',v['name'])][:22])
    p=D/'root.json'
    p.write_text(json.dumps(top,indent=1),'utf8')
    print('root',sha(p),flush=True)
def speakers():
    top=json.loads((D/'root.json').read_text('utf8'))
    keep=sorted([(int(t['name']),t['id']) for t in top if re.fullmatch('[0-9]{1,3}',t['name'])])
    assert len(keep)==len({k for k,_ in keep})
    print('speakers',len(keep),flush=True)
    inventory={}
    tic=time.perf_counter()
    def probe(z):
        sp,k=z
        records=getfolder(k)
        time.sleep(.4)
        return str(sp),records
    with ThreadPoolExecutor(max_workers=3) as workers:
        for i,(sp,items) in enumerate(workers.map(probe,keep),1):
            inventory[sp]=items
            if i==1 or i%20==0:print('catalogue',i,round(time.perf_counter()-tic),len(items),flush=True)
    p=D/'sentences.json';p.write_text(json.dumps(inventory,indent=1),'utf8')
    print('inventory',sha(p),Counter(len(v) for v in inventory.values()),flush=True)
if __name__=='__main__':
    import sys
    if 'root' in sys.argv:root()
    if 'speakers' in sys.argv:speakers()
