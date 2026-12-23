"""Read previously cached EpaDB TRAIN phone labels only. Never infer sentence grades."""
from frames import *
from map9 import trusted_pairs
from collections import Counter
import sys
B=OUT/'model9'
def map_ipa(names,items):
    result=np.full(len(names),-1,np.int64)
    ref=[];label=[]
    aliases={'AX':'AH','Th':'T','Kh':'K','Ph':'P'}
    for target,sound,sign in items:
        if sign not in ['+','-'] or (sign=='+')!=(target==sound):raise ValueError('reference disagreement')
        if target=='0':continue
        ref.append(aliases.get(target,target))
        label.append(0 if sign=='+' else 2 if sound=='0' else 1)
    for a,b in trusted_pairs(names,ref):
        result[a]=label[b]
    return result
def training_sources():
    from epa_files import CACHE,valid
    from epa_wav import normalized
    root=CACHE/'train'
    keys={p.parent.parent.name for p in root.glob('*/annotations_2/*.TextGrid')}
    speakers=sorted(keys,key=lambda k:hashlib.sha256(('EpaDB_R003'+k).encode()).hexdigest())
    assert len(speakers)==29
    base=B/'epa_phone_source'
    report=Counter()
    for p in sorted(base.glob('train/*/labels/*.csv')):
        s=p.parent.parent.name
        assert s in speakers[:19]
        name=p.stem
        lab=root/s/'transcriptions'/(name+'.lab')
        wav=root/s/'waveforms'/(name+'.wav')
        assert valid(p.relative_to(base).as_posix(),p.read_bytes())
        if not wav.exists() or not lab.exists():
            report['unavailable']+=1;continue
        for f in [lab,wav]:assert valid(f.relative_to(CACHE).as_posix(),f.read_bytes())
        text=lab.read_text('utf-8-sig').strip()
        rows=[x.split() for x in p.read_text('utf-8-sig').splitlines()]
        assert all(len(row)==6 and row[0]==f'{name}_{k}' for k,row in enumerate(rows)),name
        tags=[(target,sound,sign) for _,target,sound,sign,_,_ in rows]
        yield dict(name=name,sp=s,path=normalized(wav),text=text,tags=tags,source=dict(wav=sha(wav),label=sha(p),reference=sha(lab)))
        report['matched']+=1
    print('cached',report,flush=True)
def pack():
    from corpus import load_rows
    import sys
    sys.path.insert(0,str(OUT/'runtime8'))
    from score import load_file,policy,Neutral,Zipa,Alternative,alternate_context,combine,zipseg,word_data,word_margins,controlled_gain,torch
    sys.addaudithook(policy)
    torch.set_num_threads(2)
    target=B/'epa.npz'
    book=B/'epa13_inventory.json'
    assert not target.exists()
    tmp=B/'epa_temp';tmp.mkdir(exist_ok=True)
    # Compare normalized 16 kHz waveforms, including the historical partition.
    so=load_rows()
    digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
    overlap={digest(read(DATA/r['wav'])) for r in so}
    prompts={r['reference'].strip().upper() for r in so}
    vocabulary={v:k for k,v in json.loads((OUT/'external/hubert-base-phoneme-en/vocab.json').read_text('utf8')).items()}
    support=Counter();used=set();row=[];inventory=[]
    start=time.perf_counter()
    hub=Neutral();large=Alternative('large');zipa=Zipa()
    for j,info in enumerate(training_sources(),1):
        k=info['name'];text=info['text']
        x,reason=load_file(info['path'])
        rec=dict(id=k,sp=info['sp'],**info['source'],reason=reason)
        inventory.append(rec)
        if reason:support[reason]+=1;continue
        fingerprint=digest(x);rec['pcm']=fingerprint
        if fingerprint in used:
            support['duplicate']+=1;rec['reason']='duplicate';continue
        if fingerprint in overlap:
            support['overlap_main']+=1;rec['reason']='overlap_main';continue
        used.add(fingerprint)
        support['shared_text']+=int(text.upper() in prompts)
        p=tmp/(k+'.npz')
        if not p.exists():
            x=controlled_gain(x)[0]
            q,h=hub(x)
            z,al=combine(x,text,np.zeros((len(q),4,768),'float16'),q,h)
            assert not al['unresolved']
            z['ctx']=alternate_context(z['h'],large(x,z['ix']))
            zz=zipa(x)
            z['zip']=zipseg({'p'+str(t):u for t,u in enumerate(zz)},z['ix']).astype('float16')
            z['margins']=word_margins(q,zz[0],z['tar'],z['wi'],word_data(q,text))
            f=p.with_suffix('.partial.npz')
            np.savez(f,pcm=fingerprint,**{name:z[name] for name in ('tar','wi','num','cov','ctx','zip','margins')})
            f.replace(p)
        with np.load(p) as z:
            assert str(z['pcm'])==fingerprint
            fields={v:z[v] for v in z.files if v!='pcm'}
        labels=map_ipa([vocabulary[n] for n in fields['tar']],info['tags'])
        row.append(dict(**fields,labels=labels,sp=info['sp'],id=k))
        support['accepted']+=1
        if j in [1,10] or j%100==0:print('phonetic',j,len(row),round(time.perf_counter()-start,2),flush=True)
    fields={v:(np.stack if v=='cov' else np.concatenate)([z[v] for z in row]) for v in ['tar','wi','num','cov','ctx','zip','margins','labels']}
    for name,v in fields.items():assert np.isfinite(v).all(),name
    assert not fields['margins'][:,4].any()
    fields.update(ids=[z['id'] for z in row],speaker=[z['sp'] for z in row],n=[len(z['tar']) for z in row],nw=[len(z['margins']) for z in row])
    np.savez(target,**fields)
    counts={str(k):int((fields['labels']==k).sum()) for k in [-1,0,1,2]}
    print('support',support,'speakers',len(set(fields['speaker'])),'labels',counts,sha(target),flush=True)
    result=dict(data='EpaDB, expert phone activity +/- only',revision='c697e2994d227e8fd7d48bc014e12777a0292424',
        license='CC BY-NC 4.0',support=support,counts=counts,sp=len(set(fields['speaker'])),sha=sha(target),inventory=inventory)
    book.write_text(json.dumps(result,indent=2),'utf8')
if __name__=='__main__':pack()
