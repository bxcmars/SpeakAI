"""Offline preflight and acoustic extraction for the preselected EpaDB holdout."""
from frames import *
import struct,sys,io
from collections import Counter
def decode(b):
    if (len(b)<44 or b[:4]!=b'RIFF' or b[8:16]!=b'WAVEfmt ' or b[36:40]!=b'data' or
        struct.unpack_from('<I',b,40)[0]+44!=len(b) or struct.unpack_from('<I',b,4)[0] not in (len(b)-8,len(b)-12)):
        raise ValueError('malformed RIFF')
    fixed=b[:4]+struct.pack('<I',len(b)-8)+b[8:]
    with wave.open(io.BytesIO(fixed),'rb') as w:
        sr=w.getframerate()
        if w.getsampwidth()!=2 or w.getnchannels()!=1 or sr not in {16000,22050,24000,32000,44100,48000,88200,96000}:raise ValueError('expected supported mono PCM16')
        samples=w.readframes(w.getnframes())
        if samples!=b[44:]:raise ValueError('changed wave samples')
        a=np.frombuffer(samples,dtype='<i2').astype('float32')/32768
        if sr!=16000:
            import math
            from scipy.signal import resample_poly
            if np.mean(abs(a)>.998)>.01:raise ValueError('clipping')
            m=math.gcd(16000,sr)
            a=resample_poly(a,16000//m,sr//m)
        return np.ascontiguousarray(a,dtype=np.float32)
def validate(key,text):
    out=[]
    for i,s in enumerate(text.splitlines()):
        row=s.split()
        if len(row)!=6 or row[0]!=key+'_'+str(i) or row[3] not in ('+','-') or (row[1]==row[2])!=(row[3]=='+'):
            raise ValueError('invalid annotation row '+key+' at '+str(i))
        out.append(tuple(row[1:4]))
    if not out:raise ValueError(key)
    return out
def index(group):
    from fetch27 import catalog,split,loadpath,names,B
    from corpus import load_rows
    cfg=catalog()
    sp=split();old={v['id'] for v in cfg['items']}
    tr=json.loads((B/'epa13_inventory.json').read_text('utf8'))
    assert tr['sha']==sha(B/'epa.npz')
    train_wav={r['pcm'] for r in tr['inventory'] if not r['reason']}
    train_text={r['reference'] for r in tr['inventory'] if not r['reason']}
    assert len(train_wav)==1033
    digest=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
    protected={digest(read(DATA/r['wav'])) for r in load_rows()}
    seen=set();result=[]
    for key,paths in sorted(names(sp).items()):
        if group=='original' and key not in old:continue
        p=[loadpath(k) for k in paths]
        if None in p:raise FileNotFoundError(key)
        a,w,t=p
        try:x=decode(w.read_bytes())
        except ValueError as err:
            if str(err)!='clipping':raise
            result.append((dict(id=key,speaker=key.split('_')[0],original=key in old,skip='clipping',wave=sha(w),label=sha(a),text=sha(t)),p))
            continue
        h=digest(x)
        meta=dict(id=key,speaker=key.split('_')[0],original=key in old,shared_prompt_hash=sha(t) in train_text,
          wave=sha(w),label=sha(a),text=sha(t),pcm=h)
        if h in seen:meta['skip']='duplicate'
        elif h in train_wav or h in protected:meta['skip']='training_or_main_overlap'
        elif not 8000<=len(x)<=240000:meta['skip']='unsupported_duration'
        seen.add(h)
        result.append((meta,p))
    assert len(result)==(319 if group=='original' else 629)
    return result
def make(group):
    from fetch27 import B,catalog
    from epa13 import map_ipa
    from gop22 import features
    sys.path.insert(0,str(OUT/'runtime8'))
    from score import policy,Neutral,controlled_gain,combine,Zipa,zipseg,word_data,word_margins,torch
    sys.addaudithook(policy)
    cfg=catalog();torch.set_num_threads(2)
    t0=time.perf_counter()
    src=index(group)
    cache=B/'held27';cache.mkdir(exist_ok=True)
    vocab={v:k for k,v in json.loads((OUT/'external/hubert-base-phoneme-en/vocab.json').read_text('utf8')).items()}
    print('inventory',group,len(src),Counter(r.get('skip') for r,p in src),flush=True)
    hub=Neutral();zipa=Zipa()
    fields=['num','tar','wi','zip','margins','extra','votes']
    inventory=[];data=[]
    for j,(r,(a,w,t)) in enumerate(src,1):
        k=r['id'];inventory.append(r)
        if r.get('skip'):continue
        dest=cache/(k+'.npz')
        sig=hashlib.sha256((r['pcm']+r['label']+r['text']+sha(OUT/'gop22.py')).encode()).hexdigest()
        if not dest.exists():
            x=controlled_gain(decode(w.read_bytes()))[0]
            text=t.read_text('utf-8-sig').strip()
            q,h=hub(x)
            z,al=combine(x,text,np.zeros((len(q),4,768),'float16'),q,h)
            if al['unresolved']:
                r['skip']='phone_not_in_dictionary';continue
            p=zipa(x)
            z['zip']=zipseg({'p'+str(i):u for i,u in enumerate(p)},z['ix']).astype('float16')
            z['margins']=word_margins(q,p[0],z['tar'],z['wi'],word_data(q,text))
            z['extra']=features(q.astype('float16'),z['tar'])
            tags=validate(k,a.read_text('utf-8-sig'))
            z['votes']=map_ipa([vocab[n] for n in z['tar']],tags)
            ref=sum(u!='0' for u,v,m in tags)
            tmp=dest.with_suffix('.partial.npz')
            np.savez(tmp,sig=sig,nref=ref,**{key:z[key] for key in fields})
            tmp.replace(dest)
        with np.load(dest) as d:
            assert str(d['sig'])==sig
            item={key:d[key] for key in fields}
            r.update(nref=int(d['nref']),n=len(item['tar']),nw=len(item['margins']),trusted=int((item['votes']>=0).sum()))
        data.append(item)
        if j==1 or j%80==0:print('holdout',group,j,round(time.perf_counter()-t0,1),flush=True)
    out={key:np.concatenate([z[key] for z in data]) for key in fields}
    assert all(np.isfinite(v).all() for v in out.values())
    meta=[r for r in inventory if not r.get('skip')]
    out.update({key:np.array([r[field] for r in meta]) for key,field in [('ids','id'),('person','speaker'),('original','original'),('n','n'),('nw','nw')]})
    path=B/('held27_'+group+'.npz');tmp=path.with_suffix('.partial.npz')
    np.savez(tmp,**out);tmp.replace(path)
    book=dict(rows=inventory,selection=group,sha=sha(path),c0=cfg['c0'],c12=cfg['c12'],elapsed=time.perf_counter()-t0)
    path.with_suffix('.json').write_text(json.dumps(book,indent=2),'utf8')
    print('ready',group,len(meta),sum(r['trusted'] for r in meta),book['sha'],round(book['elapsed'],1))
if __name__=='__main__':make(sys.argv[1])
