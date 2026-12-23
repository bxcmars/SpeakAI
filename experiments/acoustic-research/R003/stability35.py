"""Controlled article replays with order changes, true padded neural head batches, and device checks."""
from pathlib import Path
import sys,json,numpy as np,hashlib,time,types
HERE=Path(__file__).resolve().parent
D=HERE/'passage34';ST=D/'stability35'
FROZEN='996a4f7afdd53a37530566a83d4a23c5bc7f4afb5593d06cf0599585252323ed'
CASES=('n000','n002','ABA_skip_paragraph','ASI_repeat','LXC_repair','R06')
def minimal(r):
    assert r['whole_score'] is None and r['official_score'] is None
    scores={};decisions=[r['state'],r['reason'],r['wave_sha256']];times={}
    for i,g in enumerate(r['segments']):
        decisions.append([g['state'],g['reason'],g['first'],g['stop']])
        if g['source_range_seconds']:times[f'f{i}']=list(g['source_range_seconds'])
        if g['research_score'] is not None:scores[str(i)]=g['research_score']
        for w in g['word_evidence']:
            times['w'+str(w['index'])]=list(w['replay_seconds'])
            decisions.append([w['index'],w['suggest_replay'],w.get('acoustic_evidence',{}).get('independent_phone_check')])
    for i,s in enumerate(r['sentences']):
        decisions.append([s['state'],s.get('reason'),s['segments']])
        if s.get('replay_seconds'):times[f's{i}']=list(s['replay_seconds'])
    for i,e in enumerate(r['content']['events']):
        decisions.append([e['kind'],e['reference_indices'],e['observed_indices'],e['source'],e['review']])
        times[f'e{i}']=list(e['replay_seconds'])
    for i,q in enumerate(r['transitions']):
        times[f't{i}']=list(q['replay_seconds']);decisions.append([q['previous'],q['following'],q['kind']])
    for i,q in enumerate(r['pauses']):times[f'p{i}']=list(q['replay_seconds'])
    overview=r.get('overview',{})
    return dict(scores=scores,times=times,decisions=decisions,word_count=overview.get('acoustic_words'),code=r['code'],grade=None)
def differences(a,b,mode):
    tol={'identity':.01,'queue':.10,'device':.5}[mode]
    time_limit=.04 if mode=='device' else .02
    ok=(a['decisions']==b['decisions'] and a['code']==b['code'] and a['word_count']==b['word_count'] and
        a['scores'].keys()==b['scores'].keys() and a['times'].keys()==b['times'].keys())
    scores=[abs(v-b['scores'][i]) for i,v in a['scores'].items() if i in b['scores']]
    endpoints=[abs(p-q) for i,w in a['times'].items() if i in b['times'] for p,q in zip(w,b['times'][i])]
    sd=max(scores,default=None);td=max(endpoints,default=None)
    bad_times={i:round(max(abs(p-q) for p,q in zip(w,b['times'][i])),6) for i,w in a['times'].items() if i in b['times']
        and max(abs(p-q) for p,q in zip(w,b['times'][i]))>time_limit+1.e-7}
    return dict(same_decisions=ok,local_slots=len(scores),replay_endpoints=len(endpoints),
        max_score_delta=None if sd is None else round(sd,7),max_endpoint_delta=None if td is None else round(td,7),
        bad_times=bad_times,local_checks_pass=bool(ok and sd is not None and td is not None and sd<=tol+1.e-7 and td<=time_limit+1.e-7))
def articles():
    from run_chain import full_rows
    data={}
    for key in ('natural','edited'):
        for s in json.loads((D/(key+'.json')).read_text('utf8')):
            if s['key'] in CASES:
                assert s['group']=='train'
                data[s['key']]=(D/s['audio'],s['text'])
    for k,p,t,_ in full_rows('local'):
        if k=='R06':data[k]=(p,t)
    assert set(data)==set(CASES)
    return data
def head_batches(head,captured,device):
    from score import alternate_context,Scorer,torch,YS,Y0
    # Same frozen ten networks, same features. Padding happens only at acoustic grading.
    def one(item):
        z,zipx,word,alt,ref=item
        ctx=alternate_context(z['h'],alt)
        mar=np.zeros((20,173),dtype=np.float32);mar[:len(word)]=z['margins'];mar[:,4]=0.
        cov=z['cov'].astype('float32').copy();cov[10]=0.
        return [z['tar'].astype(np.int64),z['wi'],z['num'],ctx,cov,np.ones(len(ctx),bool),zipx.astype('float16'),mar]
    def neural(idx):
        records=[captured[j] for j in idx]
        values=[one(row) for row in records]
        data=[]
        for i,inputs in enumerate(zip(*values)):
            tensors=[torch.as_tensor(q,device=device) for q in inputs]
            data.append(torch.stack(tensors) if i in (4,7) else torch.nn.utils.rnn.pad_sequence(tensors,batch_first=True))
        with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'):
            res=[net(*data)[:5] for _,net in head.heads]
        for j,record in enumerate(records):
            z,zipx,word,alt,ref=record;count=len(word);length=len(z['tar'])
            a,w,p,o,u=[torch.stack(t)[:,j] for t in zip(*res)]
            grade=(a.cpu().numpy()*YS+Y0).clip(0,100).mean(0,dtype=float)
            wr=(w[:,:count].cpu().numpy()*20+80).clip(0,100).mean(0,dtype=float)
            ordinal=o[:,:count].sigmoid().cpu().numpy().mean(0,dtype=float)
            ph=p[:,:length].softmax(-1).cpu().numpy().mean(0,dtype=float)
            aux=u.sigmoid().cpu().numpy().mean(0,dtype=float)
            obj=types.SimpleNamespace(config=head.config)
            obj.project=lambda *_:ref
            base=Scorer.estimate(obj,z,zipx,word,alt)
            obj.project=lambda *_:(grade,wr,ordinal,ph,ref[4],aux)
            batch=Scorer.estimate(obj,z,zipx,word,alt)
            assert np.isfinite(base[0]) and np.isfinite(batch[0])
            cut=head.config['review_cut']
            equal=bool(np.array_equal(base[1]>=cut,batch[1]>=cut) and (base[2]>=70)==(batch[2]>=70))
            yield dict(index=int(idx[j]),n=len(records),delta=abs(float(base[0])-float(batch[0])),decision=equal)
    reports=[]
    with torch.inference_mode():
        for size in (2,7,16):
            order=np.random.default_rng(3550+size).permutation(len(captured))
            entries=[e for j in range(0,len(order),size) for e in neural(order[j:j+size])]
            assert sorted([v['index'] for v in entries])==list(range(len(captured)))
            reports.append(dict(batch=size,entries=entries,max_delta=max(r['delta'] for r in entries),same=all(r['decision'] for r in entries)))
    return reports
def run(device):
    from lab34 import Reader,digest,atomic,validate,torch
    assert digest(D/'lock34.json')==FROZEN
    lock=json.loads((D/'lock34.json').read_text('utf8'))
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
            z=minimal(r)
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
