"""Before assessing other EpaDB speakers, freeze unrelated short prompts from its official test.
Do not access any test annotation. All 20 speakers reserved for new human labels only."""
from epa_files import *
from corpus import load_rows
from align import words,ref
from collections import defaultdict
from pathlib import Path
import wave
from hashlib import sha256 as digest
R=OUT/'Independent-Review'
SALT='SpeakAI-R003-fresh-ratings-20261217'
def code(s):return digest((SALT+'-'+s).encode()).hexdigest()
def norm(t):return ' '.join(words(t))
def lock():
    R.mkdir(exist_ok=True)
    others={norm(q['reference']) for q in load_rows()}
    prompts=json.loads((OUT/'external/l2arctic/locked.json').read_text('utf8'))['selection']
    others.update(norm(s) for v in prompts.values() for s in v.values())
    usable=defaultdict(dict)
    participants=set()
    for name in FILES:
        if not name.startswith('test/') or not name.endswith('.lab') or not re.fullmatch(PAT,name):continue
        spk=name.split('/')[1]
        participants.add(spk)
        stem=PurePosixPath(name).stem
        no=int(stem.split('_')[1])
        wav=name.replace('/transcriptions/','/waveforms/').replace('.lab','.wav')
        if wav not in FILES or no in [18,33,46,50,55]:continue
        t=load(name).decode('utf-8-sig').strip()
        if norm(t) in others or not (3<=len(words(t))<=10) or ref(t)[2]:continue
        if re.search('[^a-zA-Z ’\\\'.,?!;:"-]|[.!?].*[a-zA-Z]',t):continue
        with wave.open(str(CACHE/wav)) as f:
            if not (.8<=f.getnframes()/f.getframerate()<=15) or f.getsampwidth()!=2 or f.getnchannels()!=1:continue
        usable[norm(t)][spk]=(t,wav,name)
    speakers=sorted(participants,key=code)
    assert len(speakers)==20
    shared=sorted([t for t,v in usable.items() if len(v)==20],key=code)
    assert len(shared)>=16
    rows=[]
    for j,s in enumerate(speakers):
        group='train' if j<10 else 'holdout'
        for prompt in shared[(j//10)*8:(j//10+1)*8]:
            t,f,l=usable[prompt][s]
            raw=load(f)
            uid=code(f)[:14]
            rows.append(dict(key=uid,speaker=s,split=group,text=t,file=f,transcript=l,wav_sha256=digest(raw).hexdigest()))
    assert len(set(r['wav_sha256'] for r in rows))==len(rows)==160
    for field in ('speaker','text','key','file'):
        assert not {r[field] for r in rows if r['split']=='train'}&{r[field] for r in rows if r['split']=='holdout'}
    value={'source':'https://github.com/'+REPO+'/tree/'+REV,'role':'blinded rerating only','license':'CC BY-NC 4.0',
        'selection':'8 per participant, stable prompt hash order. Exclude existing development prompts and known double-annotated IDs. No annotation or model filter.',
        'salt':SALT,'rows':rows}
    path=R/'assignment.json'
    payload=json.dumps(value,indent=2,ensure_ascii=False).encode('utf8')
    if path.exists():assert path.read_bytes()==payload
    else:path.write_bytes(payload)
    print('frozen',len(speakers),len(rows),'common candidates',len(shared),sha(path))
    print('prompt ids',sorted(set(int(Path(r['file']).stem.split('_')[1]) for r in rows)))
    return rows
if __name__=='__main__':lock()
