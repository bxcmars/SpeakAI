"""One fixed, near-limit engineering control. Reuse developer speech, no new collection, grades or calibration."""
from frames import sha,read,OUT,np,json
from article_text34 import parse
from corpus34 import wave16
from scope41 import ensure
import wave
D=OUT/'passage34'
S=D/'long42'
def build():
    source=D/'edited.json'
    ensure(sha(source)==json.loads((D/'protocol40.json').read_text('utf8'))['config']['datasets']['edited'],'wrong_source_list')
    ex=next(e for e in json.loads(source.read_text('utf8')) if e['key']=='ABA_intact' and e['group']=='train')
    ensure(ex['sha']==sha(D/ex['audio']),'changed_audio')
    x=read(D/ex['audio'])
    items=ex['utterances'];sents=parse(ex['text'])['sentences']
    unit=[x[round(t['seconds'][0]*16000):round(t['seconds'][1]*16000)] for t in items]
    rng=np.random.default_rng(2026122142)
    order=[]
    for turn in range(22):
        part=list(map(int,rng.permutation(14)))
        if order and part[0]==order[-1]:part=part[1:]+part[:1]
        order+=part
    cuts=[n+i for n in range(0,len(order),14) for i in (0,4,9)]+[len(order)]
    text='\n\n'.join(' '.join(sents[order[i]]['text'] for i in range(u,v)) for u,v in zip(cuts,cuts[1:]))
    doc=parse(text)
    ensure(len(doc['words'])==2288 and len(doc['sentences'])==308 and len(doc['paragraphs'])==66,'reference_size')
    omit=list(range(60,65))+[232]
    marks=[];clock=0;parts=[]
    def emit(y):
        nonlocal clock
        start=clock;clock+=len(y);parts.append(y)
        return [start/16000,clock/16000]
    def gap(x):return emit(np.zeros(round(x*16000),np.float32))
    original={}
    for k,i in enumerate(order):
        if k in omit:continue
        if k==264:marks.append(dict(kind='long_pause',index=k,range=gap(2.65)))
        else:gap(.43 if k in cuts else .19)
        if k==146:
            marks.append(dict(kind='possible_repetition',index=k,range=emit(unit[i])))
            gap(.23)
        if k==176:
            # Repeat the first two words, interrupt with two unrelated words and start over.
            def prefix(j):
                n=ex['aligned_words'][j]['words'][1][2]-items[j]['seconds'][0]
                return unit[j][:round(n*16000)]
            a=emit(prefix(i));gap(.075)
            j=3 if i!=3 else 2
            b=emit(prefix(j));gap(.36)
            marks.append(dict(kind='possible_self_correction',index=k,range=[a[0],b[1]]))
        original[k]=dict(source=items[i]['source'],seconds=emit(unit[i]))
    gap(.3)
    ensure(1140<clock/16000<1200,'not_a_near_limit_example')
    S.mkdir(exist_ok=True)
    ref=S/'reference.txt'
    if not ref.exists():ref.write_text(text,'utf8',newline='\n')
    ensure(ref.read_text('utf8')==text,'changed_text')
    w=S/'trial.wav';wave16(w,np.concatenate(parts))
    value=dict(sha=sha(w),reference_sha256=sha(ref),version='control-308-v1',seconds=clock/16000,
       source='known_development_recording_repeated_and_edited',speaker=ex['speaker'],original=original,drop=omit,
       expected_words=sum(doc['sentences'][k]['stop']-doc['sentences'][k]['first'] for k in original),
       anchors=marks,original_reference_words=len(doc['words']),whole_score=None)
    dst=S/'manifest.json'
    out=json.dumps(value,indent=1,allow_nan=False)
    if dst.exists():ensure(dst.read_text('utf8')==out,'changed_expected_positions')
    else:dst.write_text(out,'utf8')
    print(sha(dst),value['seconds'],value['expected_words'],len(original),marks)
if __name__=='__main__':build()
