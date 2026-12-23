"""Use only the corpus-supplied word tiers. Do not use model timing to select endpoints."""
from frames import *
from collections import Counter
from praatio import textgrid
import re
D=OUT/'external/l2arctic/paired-phrases'
def norm(t):return re.findall("[a-z]+(?:'[a-z]+)*",t.lower().replace('’',"'"))
def select(q):
    if q.get('missing'):return dict(skip='missing_'+q['missing'])
    parent=D/q['speaker']
    wavepath=parent/(q['prompt']+'.wav')
    tierpath=wavepath.with_suffix('.TextGrid')
    for flag,p in [('textgrid_sha',tierpath),('wav_sha',wavepath),('transcript_sha',wavepath.with_suffix('.txt'))]:
        assert sha(p)==q[flag]
    with wave.open(str(wavepath)) as f:duration=f.getnframes()/f.getframerate()
    full=norm(q['source'])
    target=norm(q['target'])
    places=[i for i in range(len(full)) if full[i:i+len(target)]==target]
    assert len(places)==1
    i=places[0];j=i+len(target)
    if norm(q['observed_text'])!=full:return dict(skip='text_mismatch')
    info=textgrid.openTextgrid(str(tierpath),includeEmptyIntervals=False)
    entries=[x for x in info.getTier('words').entries if norm(x.label)]
    units=[w for e in entries for w in norm(e.label)]
    if units!=full or len(entries)!=len(full):return dict(skip='source_alignment_labels')
    # Use up to 80 ms of neighboring silence but no neighboring word content.
    lo=max(entries[i-1].end if i>0 else 0.,entries[i].start-.08,0.)
    hi=min(entries[j].start if j<len(entries) else duration,entries[j-1].end+.08,duration)
    return dict(start=lo,end=hi,duration=hi-lo)
def run():
    rows=json.loads((D/'records.json').read_text('utf8'))
    assert len(rows)==144 and len({r['speaker'] for r in rows})==24
    assert len([q for q in rows if q.get('wav_sha')])==len({q['wav_sha'] for q in rows if q.get('wav_sha')})
    seen=Counter((r['speaker'],r['group']) for r in rows)
    assert set(seen.values())=={2}
    for r in rows:r.update(select(r))
    output=D/'excerpts.json'
    data=json.dumps(rows,indent=2).encode('utf8')
    if not output.exists():output.write_bytes(data)
    assert output.read_bytes()==data
    print('excerpts',sha(output),Counter(r.get('skip','ready') for r in rows),np.percentile([r['duration'] for r in rows if not r.get('skip')],[0,50,100]))
if __name__=='__main__':run()
