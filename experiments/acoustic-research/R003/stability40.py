"""Final article challenge. Includes actual correction, fallback and long-gap cases. No grade labels."""
from stability35 import D,json,np,time,sys,head_batches,minimal
from frames import sha
FROZEN='c802b37efd13119130cb4a6a7b86e1ef7922d53f6410e408393aa8597fbaba92'
ST=D/'stability40'
CASES=('n006','n210','n196','n232','YBAA_skip_paragraph','LXC_repair')

def articles():
    data={}
    for key in ('natural','edited'):
        for ex in json.loads((D/(key+'.json')).read_text('utf8')):
            if ex['key'] in CASES:
                p=D/ex['audio'];assert sha(p)==ex['sha']
                data[ex['key']]=(p,ex['text'])
    assert set(data)==set(CASES)
    return data
def extract(r):
    out=minimal(r)
    out['decisions'].extend([r['interference_check']['applied'] if r.get('interference_check') else False,
        r['review_only_sentences'],r.get('contextual_spoken_forms'),r.get('pause_adjustments'),
        r['phonetic_coverage']['unsupported_sentences'],[q['cue'] for q in r['independent_skip_cues']],
        [q['previous'] for q in r['boundary_adjustments']]])
    for k,s in enumerate(r.get('speech_breaks',[])):
        out['times'][f'vad{k}']=s['replay_seconds']
        out['decisions'].append(['voice_gap',k,s['transition']])
    for i,s in enumerate(r['sentences']):
        if s.get('review_only_seconds'):out['times'][f'only{i}']=s['review_only_seconds']
    out['features']=r['article_features']
    return out
def run(device):
    from lab34 import digest,atomic,validate,torch
    from reading40 import Reader
    assert digest(D/'protocol40.json')==FROZEN
    lock=json.loads((D/'protocol40.json').read_text('utf8'))['config']
    ST.mkdir(exist_ok=True)
    engine=Reader(device)
    assert engine.fingerprints==lock['versions']
    data=articles();start=time.perf_counter();head=engine.head
    old=head.project;capture=[]
    def save(z,zipx,word,alt):
        out=old(z,zipx,word,alt)
        capture.append((z,zipx,word,alt,out))
        return out
    for wave in range(5):
        order=list(CASES) if not wave else list(np.random.default_rng(3500+wave).permutation(CASES))
        head.project=save if not wave else old
        for k in order:
            p,t=data[k]
            path=ST/f'{device}_{wave}_{k}.json'
            if wave and path.exists():
                stored=json.loads(path.read_text('utf8'))
                assert stored['decisions'][2]==digest(p) and stored['code']==lock['versions']
                continue
            r=engine.read(p,t)
            validate(r);assert r['code']==lock['versions']
            z=extract(r)
            if path.exists():assert json.loads(path.read_text('utf8'))==z
            else:atomic(path,z)
            print(device,wave,k,len(z['scores']),round(time.perf_counter()-start,2),flush=True)
        if not wave:
            head.project=old
            checks=head_batches(head,capture,device)
            print('true padded batches',len(capture),[(v['batch'],v['max_delta'],v['same']) for v in checks],flush=True)
            atomic(ST/f'{device}_batch.json',checks)
            capture.clear()
    print('finished',device,round(time.perf_counter()-start,2),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20) if device=='cuda' else 0,flush=True)
if __name__=='__main__':
    run(sys.argv[1])
