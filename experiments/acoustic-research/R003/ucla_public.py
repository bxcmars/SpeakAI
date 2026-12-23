"""Read the public, anonymously shared UCLA database listing. Store no session or user information."""
from frames import OUT,sha,json
import requests,re,time
from concurrent.futures import ThreadPoolExecutor
D=OUT/'external/ucla-public'
S='iu8mmvuh16a19e8phjg0ol8gub0zyzf9'
BASE='https://ucla.app.box.com/s/'+S
def listing(folder='',page=1):
    assert re.fullmatch(r'[0-9]*',str(folder)) and 0<page<80
    url=BASE+('/folder/'+str(folder) if folder else '')+('?page='+str(page) if page>1 else '')
    resp=requests.get(url,timeout=30);resp.raise_for_status()
    if 'Box.postStreamData = ' not in resp.text:raise ValueError('No public listing')
    result=json.JSONDecoder().raw_decode(resp.text.split('Box.postStreamData = ',1)[1])[0]
    return result
def parts(x):
    if type(x)==dict:
        if 'typedID' in x and 'grantedPermissions' in x:
            yield {k:x[k] for k in ['id','name','type','itemSize','filesCount','parentFolderID'] if k in x}|dict(download=x['grantedPermissions'].get('itemDownload'))
        else:
            for y in x.values():yield from parts(y)
    elif type(x)==list:
        for y in x:yield from parts(y)
if __name__=='__main__':
    import sys
    for folder in sys.argv[1:] or ['']:
        t=listing(folder)
        print(list(t.keys()))
        for name,r in t.items():
            if 'folder' in name.lower() or 'shared' in name.lower():
                print(name[:80],list(r.keys())[:14])
        info=list(parts(t))
        print(len(info),[(v.get('name'),v.get('id'),v.get('download')) for v in info][:36],flush=True)

