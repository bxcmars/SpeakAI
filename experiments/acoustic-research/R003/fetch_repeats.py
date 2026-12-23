"""Secondary natural repeated-phrase probe. All repeated stretches of >=6 tokens across different scripts."""
from fetch_arctic import *
from collections import defaultdict
R=DIR/'paired-phrases'
def phrases():
    get_sources()
    pairs=defaultdict(list);log={}
    for k,t in re.findall(r'\(\s*(arctic_[ab]\d{4})\s+"(.*)"\s*\)',(DIR/'PROMPTS').read_text('utf8')):
        toks=norm(t).split()
        log[k]=norm(t)
        for i in range(len(toks)-5):
            for j in range(i+6,len(toks)+1):pairs[' '.join(toks[i:j])].append(k)
    by_pair={}
    for phrase,ids in pairs.items():
        if len(set(ids))<2:continue
        assert len(set(ids))==len(ids)==2
        key=tuple(sorted(ids))
        if len(phrase)>len(by_pair.get(key,'')):by_pair[key]=phrase
    groups=[dict(key='pair'+str(i+1),ids=list(keys),target=t,full=[log[k] for k in keys]) for i,(keys,t) in enumerate(sorted(by_pair.items()))]
    assert len(groups)==3
    R.mkdir(exist_ok=True,parents=True)
    path=R/'plan.json'
    v=json.dumps(dict(revision=REVISION,selection='longest exact shared substring >=6 words; unfiltered speakers; source alignment only',groups=groups,people=sorted(INFO)),indent=2).encode()
    if not path.exists():path.write_bytes(v)
    assert path.read_bytes()==v
    return groups
def fetch(s,groups):
    dest=R/s
    dest.mkdir(exist_ok=True,parents=True)
    done=dest/'inventory.json'
    if done.is_file():return json.loads(done.read_text('utf8'))
    rows=[]
    for attempt in range(5):
        try:
            a,h=open_archive(s)
            paths={(p.parent.name.lower(),p.name.lower()):v for v in h.namelist() if not v.startswith('__MACOSX/') for p in (PurePosixPath(v),)}
            rows=[]
            for g in groups:
                for k,t in zip(g['ids'],g['full']):
                    row=dict(id=s+'_'+k,speaker=s,group=g['key'],prompt=k,target=g['target'],source=t)
                    for sd,ext in [('transcript','.txt'),('textgrid','.TextGrid'),('wav','.wav')]:
                        name=k+ext
                        entry=paths.get((sd,name.lower()))
                        if entry is None:row['missing']=sd;break
                        p=dest/name
                        info=h.getinfo(entry)
                        if info.file_size>4_000_000:raise ValueError('remote size')
                        a.prefetch=min(info.compress_size+512,1_999_999)
                        content=p.read_bytes() if p.exists() else h.read(info)
                        if (len(content),zipfile.crc32(content))!=(info.file_size,info.CRC):raise ValueError('CRC')
                        if not p.exists():p.write_bytes(content)
                        row[sd+'_sha']=sha(p)
                        if sd=='transcript':row['observed_text']=norm(content.decode('utf-8-sig'))
                    rows.append(row)
            h.close()
            done.write_text(json.dumps(rows,indent=2),'utf8')
            print(s,len(rows),sum('missing' in r for r in rows),a.transferred,flush=True)
            return rows
        except (OSError,ValueError,zipfile.BadZipFile) as e:
            print(s,attempt,str(e)[:180],flush=True)
            if attempt>=4:raise
            time.sleep(3+attempt*5)
if __name__=='__main__':
    gs=phrases()
    print(gs,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=[r for group in pool.map(lambda s:fetch(s,gs),sorted(INFO)) for r in group]
    assert len(rows)==144
    p=R/'records.json'
    data=json.dumps(rows,indent=1).encode()
    if not p.exists():p.write_bytes(data)
    assert p.read_bytes()==data
    print(sha(p),'missing',sum('missing' in r for r in rows),'transcript variation',sum(r['source']!=r.get('observed_text') for r in rows),flush=True)

