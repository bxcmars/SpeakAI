"""Existing recordings only. Construct timing controls without fabricating human scores."""
from frames import *
import re,sys,math
from scipy.signal import resample_poly
from article_text34 import parse
D=OUT/'passage34';D.mkdir(exist_ok=True)
ARCTIC=OUT/'external/l2arctic'
SAA=OUT/'external/passage-saa'
def wave16(path,x):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial.wav')
    with wave.open(str(tmp),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed'))
        f.writeframes(np.clip(np.rint(x*32768),-32768,32767).astype('<i2').tobytes())
    if path.exists():
        assert sha(path)==sha(tmp)
        tmp.unlink()
    else:tmp.replace(path)
def signal(path):
    import soundfile as sf
    x,sr=sf.read(str(path),dtype='float32',always_2d=True)
    x=x.mean(1)
    if sr!=16000:
        den=math.gcd(16000,sr)
        x=resample_poly(x,16000//den,sr//den).astype('float32')
    assert np.isfinite(x).all()
    return x
def dump(file,obj):
    tmp=file.with_suffix('.working.json')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),'utf8');tmp.replace(file)
def canonical():
    path=OUT/'external/public-index/hf-a3a7f053ae2e.json'
    assert sha(path)=='d5215a7b83d6807d17f734f8c612378e8a888f8a503af2e56f899597456c4d02'
    source=next(r for r in json.loads(path.read_text('utf8'))['rows'] if r['id']=='KoelLabs/speech-accent-context')
    t=re.search(r'"(Please call Stella.*?station\.)"',source['description'],re.S)[1]
    return re.sub(r'\s+',' ',t).strip()
def natural():
    path=SAA/'audio_inventory.json'
    assert sha(path)=='544e9778ebf26c3d5f19e9e912118de4ccdb02d1d33407fcedf3d6071d3643f2'
    book=json.loads(path.read_text('utf8'))
    names=sorted(book,key=lambda k:hashlib.sha256(('passage34|'+k).encode()).hexdigest())
    assert len(names)==286
    text=canonical()
    (D/'natural-reference.txt').write_text(text,encoding='utf8')
    records=[]
    for i,k in enumerate(names):
        f=SAA/'audio'/k
        assert f.parent.resolve()==(SAA/'audio').resolve() and sha(f)==book[k]['sha256']
        x=signal(f)
        dest=D/'natural'/f'{i:03d}.wav'
        wave16(dest,x)
        records.append(dict(key=f'n{i:03d}',speaker=f'n{i:03d}',origin=k,input_hash=book[k]['sha256'],
            group='train' if i<24 else 'holdout',audio=str(dest.relative_to(D)),seconds=len(x)/16000,
            sha=sha(dest),text=text,kind='continuous_reading',labels=None))
    assert len(set(r['sha'] for r in records))==len(records)
    dump(D/'natural.json',records)
    print('natural',len(records),len(parse(text)['words']),len(parse(text)['sentences']),flush=True)
def grid(path):
    text=path.read_text('utf-8-sig')
    main=text.split('name = "words"')[1].split('item [')[0]
    entries=re.findall(r'intervals\s*\[\d+\]:\s*xmin\s*=\s*([\d.eE+-]+)\s*xmax\s*=\s*([\d.eE+-]+)\s*text\s*=\s*"([^"]*)"',main)
    return [(w.lower().strip(),float(a),float(b)) for a,b,w in entries if w.strip() and w.strip().lower() not in ('sp','sil','<sil>','<eps>','spn')]
def load_speaker(items):
    sounds=[];words=[]
    assert len(items)==14
    for r in items:
        root=ARCTIC/'corpus'/r['speaker']
        p=root/(r['prompt']+'.wav');tg=p.with_suffix('.TextGrid')
        assert sha(p)==r['wav_sha'] and sha(tg)==r['annotation_sha']
        x=signal(p)
        g=grid(tg)
        if not g:raise ValueError(r['id'])
        sounds.append(x);words.append(g)
    return sounds,words
def join(items,sig,tiers,kind):
    sp=items[0]['speaker'];group=items[0]['group']
    source=[it['text'].rstrip('.?!')+'.' for it in items]
    cut=[0,4,9,14];paragraphs=list(zip(cut,cut[1:]))
    text='\n\n'.join(' '.join(source[i:j]) for i,j in paragraphs)
    d=parse(text);assert len(d['sentences'])==14
    seq=[];n=0;windows=[];events=[];word_clock=[]
    def emit(x):
        nonlocal n
        lo=n/16000;seq.append(x);n+=len(x)
        return [lo,n/16000]
    def quiet(sec):return emit(np.zeros(round(sec*16000),np.float32))
    def part(i,a,b):
        return sig[i][round(tiers[i][a][1]*16000):round(tiers[i][b-1][2]*16000)]
    drop={'skip_sentence':[6],'skip_paragraph':list(range(4,9)),'lost_start':[0],'lost_end':[13]}.get(kind,[])
    quiet(.2)
    for i,r in enumerate(items):
        if i in drop:continue
        if i and windows:
            if kind=='long_pause' and i==7:
                w=quiet(2.65);events.append(dict(type='pause',before=i,range_seconds=w))
            else:quiet(.45 if i in cut else .20)
        if kind=='repeat' and i==3:
            w=emit(sig[i]);quiet(.23)
            events.append(dict(type='repeat',before=i,range_seconds=w))
        if kind=='repair' and i==7:
            j=3 if tiers[3][0][0]!=tiers[i][2][0] else 2
            start=n/16000
            emit(part(i,0,2));quiet(.075);emit(part(j,0,2));quiet(.36)
            events.append(dict(type='repair',before=i,range_seconds=[start,n/16000],piece_sources=[items[i]['id'],items[j]['id']]))
        lo,hi=emit(sig[i])
        windows.append(dict(index=i,source=r['id'],seconds=[lo,hi]))
        word_clock.append(dict(index=i,words=[(w,round(lo+a,5),round(lo+b,5)) for w,a,b in tiers[i]]))
    quiet(.18)
    key=sp+'_'+kind
    dest=D/'edited'/f'{key}.wav';wave16(dest,np.concatenate(seq))
    return dict(key=key,speaker=sp,group=group,origin='same_speaker_edited_audio_only',audio=str(dest.relative_to(D)),
        sha=sha(dest),seconds=n/16000,text=text,kind=kind,expected_missing=drop,events=events,utterances=windows,
        aligned_words=word_clock,labels=None)
def edited():
    path=ARCTIC/'corpus.json'
    assert sha(path)=='89f0fd6822229bd08b66d860208edbc815558eb316e4a2d42da4115cf92dd7a1'
    rows=json.loads(path.read_text('utf8'));items=[]
    for sp in sorted(set(r['speaker'] for r in rows)):
        own=[r for r in rows if r['speaker']==sp]
        x,g=load_speaker(own)
        assert len(set(row['group'] for row in own))==1
        for kind in ('intact','skip_sentence','skip_paragraph','lost_start','lost_end','repeat','repair','long_pause'):
            items.append(join(own,x,g,kind))
    assert len(items)==24*8
    dump(D/'edited.json',items)
    print('edited',len(items),'seconds',round(sum(r['seconds'] for r in items),2),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='natural':natural()
        elif name=='edited':edited()
        else:raise ValueError(name)
