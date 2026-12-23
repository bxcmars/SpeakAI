"""Stage local clips with only RIFF length normalized. Never read or predict any score."""
import sys,os
from pathlib import Path
from epa_wav import D,OUT,normalized,sha
import json,hashlib
R=OUT/'Independent-Review'
sys.path.insert(0,str(R))
from rate import assignment,wordcount,LOCK
def immutable(p,data):
    if p.exists():
        if p.read_bytes()!=data:raise ValueError('Existing file differs: '+p.name)
    else:
        with p.open('xb') as f:f.write(data)
def clips(create=False):
    rows=assignment()
    if create:(R/'clips').mkdir(exist_ok=True)
    contents={}
    blocks={}
    for split in ['train','holdout']:
        subset=[q for q in rows if q['split']==split]
        people={q['speaker'] for q in subset}
        texts={q['text'] for q in subset}
        assert len(people)==10 and len(texts)==8 and len(subset)==80
        assert len({(q['speaker'],q['text']) for q in subset})==80
        blocks[split]=people,texts
    for a,b in zip(*blocks.values()):assert not a.intersection(b)
    for r in rows:
        path=(D/'materials'/r['file']).resolve()
        assert path.is_relative_to((D/'materials'/'test').resolve())
        if sha(path)!=r['wav_sha256']:raise ValueError(r['key'])
        t=(D/'materials'/r['transcript']).read_text('utf-8-sig').strip()
        assert 3<=wordcount(r)<=10 and r['text']==t
        p=normalized(path) if create else (D/'wav-canonical'/r['file'])
        if not p.exists():p=path
        original=path.read_bytes();current=p.read_bytes()
        assert len(current)==len(original) and original[:4]+original[8:]==current[:4]+current[8:]
        assert len(current)==int.from_bytes(current[4:8],'little')+8
        k=r['key']
        dest=R/'clips'/(k+'.wav')
        if create:immutable(dest,current)
        if dest.read_bytes()!=current:raise ValueError('Mismatched audio '+k)
        contents[k]=sha(dest)
    assert len(set(contents.values()))==160
    p=R/'clips.json'
    if create:immutable(p,json.dumps(contents,sort_keys=True,indent=2).encode('utf8'))
    assert json.loads(p.read_text('utf8'))==contents
    return {"prompts":16,"speakers":20,"clips":len(rows),"assignment":LOCK,"clips_sha256":sha(p)}
def launchers():
    for file,arg in [('A','A'),('B','B'),('进度','')]:
        script=['@echo off','setlocal','chcp 65001 > nul',r'set "PY=D:\miniconda3\envs\SpeakAI\python.exe"',
            'if not exist "%PY%" set "PY=python"','set "PYTHONUTF8=1"','"%PY%" -B "%~dp0rate.py" '+arg,'pause','endlocal']
        immutable(R/(file+'.cmd'),('\r\n'.join(script)+'\r\n').encode('ascii'))
if __name__=='__main__':
    print(clips(True));launchers()

