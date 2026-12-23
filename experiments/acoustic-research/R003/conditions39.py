"""Only failed original-contrast clips, missing lexical anchors and fixed interference controls."""
from reading39 import Reader,signature
from lab34 import validate,atomic,torch
from measure34 import *
from frames import read
from article_engine34 import quality,controlled_gain
from run_chain import full_rows
from line39 import clean
import time
C=D/'correction39'
CASES={'n000':50,'n002':60,'n006':0,'ABA_intact':49.9,'ASI_repeat':60.1,'LXC_repair':0,'ABA_skip_paragraph':50}
def interfere(x,f):
    amp=float(np.sqrt(np.mean(x**2)))
    u=np.arange(len(x))/16000
    n=amp*(np.sqrt(2)*np.sin(2*np.pi*f*u+.43) if f else np.ones(len(u)))
    gain=min(1.,.93/np.max(np.abs(x+n)))
    return ((x+n)*gain).astype('float32'),gain
def local(r):
    return {(g['first'],g['stop']):g['research_score'] for g in r['segments'] if g['research_score'] is not None}
def events(r):
    return [(e['kind'],e['sentence']) for e in r.get('content',{}).get('events',[]) if e['kind'] in
        ('possible_sentence_skip','possible_paragraph_skip','possible_repetition','possible_self_correction')]
def evaluate(engine,device):
    base=C/device;base.mkdir(exist_ok=True,parents=True)
    tick=time.perf_counter()
    stats=[]
    for folder in ('full_dev2','frozen34'):
        _,pairs=read_runs(folder)
        for ex,r in pairs:
            name=ex['key']
            if folder=='full_dev2' and name not in CASES:continue
            if folder=='frozen34' and (ex['kind']!='continuous_reading' or r.get('overview',{}).get('located_sentences')==4):continue
            source=D/ex['audio'];assert sha(source)==ex['sha']
            path=base/(name+'.json')
            x=read(source)
            condition='original'
            if folder=='full_dev2':
                hz=CASES[name];z,gain=interfere(x,hz)
                condition='dc' if not hz else f'{hz}_hz'
                cause=quality(controlled_gain(z)[0])[1]
                y=clean(z,cause)
                residual=None if not y else float(10*np.log10((np.mean((gain*x)**2)+1e-14)/(np.mean((y[0]-gain*x)**2)+1e-14)))
            if not path.exists():
                if folder=='frozen34':v=engine.read(source,ex['text'])
                else:
                    v=engine.process(z,ex['text'])
                    import hashlib
                    v['array_sha256']=hashlib.sha256(z.tobytes()).hexdigest()
                    v['wave_sha256']=None;v['condition']=condition;v['base_sha']=ex['sha']
                validate(v)
                atomic(path,v)
            v=json.loads(path.read_text('utf8'))
            assert v['code']==signature() and v['device']==device
            if folder=='frozen34':assert v['wave_sha256']==ex['sha']
            else:
                import hashlib
                assert v['array_sha256']==hashlib.sha256(z.tobytes()).hexdigest() and v['base_sha']==ex['sha']
            old=local(r);new=local(v)
            overlap=old.keys()&new.keys()
            delta=[abs(old[k]-new[k]) for k in overlap]
            info=v.get('interference_check',{})
            report=dict(key=name,condition=condition,original_state=r['state'],state=v['state'],reason=v['reason'],adjusted=info.get('applied',False),
                reference_words=len(r['document']['words']),old_acoustic=r.get('overview',{}).get('acoustic_words',0),
                new_acoustic=v.get('overview',{}).get('acoustic_words',0),new_located=v.get('overview',{}).get('located_sentences',0),
                supplementary=v['review_only_sentences'],before_events=events(r),after_events=events(v),valid_before=len(old),valid_now=len(new),
                common=len(overlap),abs_delta=delta,snr_after_db=residual if folder=='full_dev2' else None)
            stats.append(report)
            print(name,condition,report['adjusted'],report['state'],report['old_acoustic'],report['new_acoustic'],
                report['supplementary'],events(r)==events(v),len(delta),round(max(delta,default=0.),2),
                round(time.perf_counter()-tick,2),flush=True)
    return stats
def controls(engine,device):
    rows={}
    for k,p,t,f in full_rows('control'):
        if k not in ('wrong_reference','background_noise','silence','low_volume'):continue
        from article_engine34 import load_file
        x,bad=load_file(p,maximum=1200.);assert not bad
        y,_=interfere(x,50)
        if k in ('silence','low_volume'):y=(y+.05*np.sin(2*np.pi*50*np.arange(len(y))/16000)).astype('float32')
        row=engine.process(y,t);validate(row)
        rows[k]=dict(state=row['state'],reason=row['reason'],confirmed=bool(row.get('overview')),scores=len(local(row)),
                     recovered=row.get('interference_check',{}).get('applied',False))
        assert not local(row)
        print('guard',k,rows[k],flush=True)
    return rows
def run(device):
    engine=Reader(device)
    stats=evaluate(engine,device)
    controls_report=controls(engine,device)
    generated=[r for r in stats if r['condition']!='original']
    response=dict(results=stats,controlled_deltas=dist([d for r in generated for d in r['abs_delta']]),controls=controls_report,
        peak_mib=round(torch.cuda.max_memory_allocated()/2**20) if device=='cuda' else None)
    atomic(C/device/'report.json',response)
    print(response['controlled_deltas'],response['peak_mib'],flush=True)
if __name__=='__main__':run(sys.argv[1])
