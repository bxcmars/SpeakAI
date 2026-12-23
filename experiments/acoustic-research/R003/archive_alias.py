"""No fuzzy joins. Only whitespace in OSF filenames differs, and there are no collisions."""
from archive_audio import *
def mapping():
    index=json.loads((D/'flac_index.json').read_text('utf8'))
    normalized={name.replace(' ',''):name for name in index}
    assert len(normalized)==len(index)==3019
    names=[r['name']+'.flac' for r in targets()]
    assert set(names)<=set(normalized)
    items={k:dict(source=normalized[k],size=index[normalized[k]][0],
        sha256=index[normalized[k]][1],link=index[normalized[k]][2]) for k in names}
    assert len(set(row['sha256'] for row in items.values()))==len(items)
    return items
def collect():
    items=mapping()
    (D/'audio_inventory.json').write_text(json.dumps(items,indent=2),'utf8')
    for name,r in items.items():
        if r['source']==name:continue
        assert re.fullmatch(r'https://osf.io/download/[a-z0-9]+/',r['link'])
        print(name,one([name,r['size'],r['sha256'],r['link']]),flush=True)
    print('manifest',len(items),sha(D/'audio_inventory.json'),flush=True)
if __name__=='__main__':collect()
