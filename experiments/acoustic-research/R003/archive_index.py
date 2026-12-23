"""Inventory public Speech Accent Archive lossless sources, with OSF checksums. No waveform transfer here."""
from archive_meta import *
import csv
def targets():
    table=(D/'us_tgt.txt').read_text('utf8')
    lines=list(csv.DictReader(table.splitlines(),delimiter=' ',quotechar='"'))
    assert len(lines)==len(set(z['name'] for z in lines))==286
    assert all(re.fullmatch('[a-z0-9_-]+',z['name']) for z in lines)
    return lines
def index(node,format):
    parent=json.loads((D/(node+'.json')).read_text('utf8'))['data']
    folder=next(r for r in parent if r['attributes']['name']==format+'_files')
    base=folder['relationships']['files']['links']['related']['href']
    assert base.startswith(f'https://api.osf.io/v2/nodes/{node}/files/osfstorage/')
    href=base+'?page[size]=100'
    allfiles={}
    for j in range(1,100):
        if not href:break
        assert href.startswith(base),href
        path=D/format/f'page{j:02}.json'
        for a in range(4):
            try:
                raw=get(href,path,True)
                break
            except requests.exceptions.RequestException as exc:
                if a==3:raise
                time.sleep(3**(a+1))
        data=json.loads(raw)
        for r in data['data']:
            s=r['attributes']
            info=(s['size'],s['extra']['hashes']['sha256'],r['links'].get('download'))
            if s['kind']!='file':print('subfolder',s['name']);continue
            assert s['name'] not in allfiles
            allfiles[s['name']]=info
        if j==1:print(data['links'],list(allfiles.items())[:2],flush=True)
        href=data['links'].get('next')
        if href:time.sleep(.68)
    assert not href
    dest=D/(format+'_index.json')
    dest.write_text(json.dumps(allfiles,indent=2),'utf8')
    names=[r['name']+'.'+format for r in targets()]
    print(len(allfiles),sum(k in allfiles for k in names),sum(allfiles[k][0] for k in names if k in allfiles),[k for k in names if k not in allfiles][:10],flush=True)
if __name__=='__main__':index(*sys.argv[1:3])
