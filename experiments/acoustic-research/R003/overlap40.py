"""Local audio evidence index to screen new public whole readings against prior use. No identities inferred."""
from frames import OUT,LOCAL,ROOT,DATA,MAN,sha,json,Path
from passage_records import pcm_id
from run_chain import full_rows
from collections import Counter
D=OUT/'passage34'
A=D/'experts40'
def files():
    for row in json.loads(MAN.read_text('utf-8-sig'))['recordings']:
        yield 'short_history_'+row['split'],DATA/row['wav'],None
    for row in json.loads((OUT/'external/l2arctic/corpus.json').read_text('utf8')):
        yield 'source_arctic',OUT/'external/l2arctic/corpus'/row['speaker']/(row['prompt']+'.wav'),row['wav_sha']
    for p in (OUT/'external/epadb').rglob('*.wav'):yield 'source_epadb',p,None
    for name in ('edited','natural'):
        for ex in json.loads((D/(name+'.json')).read_text('utf8')):
            yield 'engineering_'+name,D/ex['audio'],ex['sha']
    for name in ('local','control'):
        for k,p,t,f in full_rows(name):
            yield 'engineering_'+name,p,None
    for p in (D/'long35').glob('*.wav'):yield 'engineering_long',p,None
def collect():
    A.mkdir(exist_ok=True)
    counts=Counter();skipped=Counter()
    wave={};pcm={}
    for i,(src,path,want) in enumerate(files(),1):
        h=sha(path)
        if want and h!=want:raise ValueError('changed_media')
        d=pcm_id(path)
        counts[src]+=1
        wave.setdefault(h,set()).add(src)
        if d:pcm.setdefault(d,set()).add(src)
        else:skipped[src]+=1
        if i%2000==0:print(i,flush=True)
    for ex in json.loads((D/'natural.json').read_text('utf8')):
        wave.setdefault(ex['input_hash'],set()).add('natural_source')
    overlap=[v for v in pcm.values() if len(v)>1]
    pairs=Counter(tuple(sorted(v)) for v in overlap)
    out=dict(counts=dict(counts),file_digests=len(wave),pcm_digests=len(pcm),unreadable_pcm=dict(skipped),
             across_sets={'|'.join(k):v for k,v in pairs.items()},
             applicability='known local exact bytes or matching PCM and format, not unknown upstream data, transcodes or speakers')
    print(out,flush=True)
    tmp=A/'prior.tmp.json'
    tmp.write_text(json.dumps(dict(summary=out,wave={k:sorted(v) for k,v in wave.items()},pcm={k:sorted(v) for k,v in pcm.items()}),sort_keys=True),'utf8')
    tmp.replace(A/'prior.json')
if __name__=='__main__':collect()
