"""Reproduce the manual anchors, keeping both measurements. No speech annotations enter the model."""
from article_engine34 import HERE,load_file,controlled_gain,Voice,verify,digest
from frames import LOCAL,ROOT
from measure34 import D, read_runs, total,dist,np,json,sys
from speechpauses38 import extend
import csv,time
A=D/'speech38'
def run():
    A.mkdir(exist_ok=True);model=Voice()
    verify()
    with (LOCAL/'data/pronunciation/pause-boundaries.csv').open(encoding='utf-8-sig') as f:
        refs={u['sample_id']:[float(u[x]) for x in ('start_seconds','end_seconds')] for u in csv.DictReader(f)}
    old=json.loads((LOCAL/'audio/pronunciation/pauses/20261204T082446069554Z/metrics.json').read_text('utf8'))['samples']
    local=json.loads((D/'local_cuda.json').read_text('utf8'))
    result={}
    for key,truth in refs.items():
        row=local[key];p=ROOT/old[key]['input']
        assert digest(p)==old[key]['input_sha256']==row['wave_sha256']
        x,reason=load_file(p,maximum=1200.);assert not reason
        extend(row,model.frames(controlled_gain(x)[0]))
        e=row['transitions'][0]
        act=e.get('speech_break_range_seconds')
        result[key]=dict(human=truth,wave_sha256=digest(p),quiet=e.get('quiet_range_seconds'),voice=act,
            duration=e.get('speech_break_seconds'),absolute_errors=[round(abs(k-u),5) for k,u in zip(truth,act)] if act else None,
            duration_error=round(abs(truth[1]-truth[0]-(act[1]-act[0])),5) if act else None,
            clip_seconds=e['replay_seconds'])
        print(key,result[key],flush=True)
    (A/'anchors.json').write_text(json.dumps(result,indent=1),'utf8')
    start=time.perf_counter()
    for folder in ('full_dev2','frozen34'):
        pairs=read_runs(folder,True)[1]
        items=[];known=[];pauses=[];mistakes=[]
        for ex,row in pairs:
            if not ex.get('utterances'):continue
            p=D/ex['audio'];assert digest(p)==row['wave_sha256']
            x,reason=load_file(p,maximum=1200.);assert not reason
            extend(row,model.frames(controlled_gain(x)[0]))
            if ex['kind']=='long_pause':
                wind=ex['events'][0]['range_seconds']
                edge=next((e for e in row['transitions'] if e['previous']==6 and e['following']==7),{})
                window=edge.get('speech_break_range_seconds') or [0.,0.]
                score=max(0.,min(wind[1],window[1])-max(wind[0],window[0]))/(wind[1]-wind[0])
                pauses.append(score)
            if ex['kind']=='intact':
                for e in row['transitions']:
                    a,b=e['previous'],e['following']
                    left=ex['utterances'][a]['seconds'][1];right=ex['utterances'][b]['seconds'][0]
                    if right-left<.25:continue
                    u,v=e.get('speech_break_range_seconds') or [0.,0.]
                    cover=max(0.,min(right,v)-max(left,u))/(right-left)
                    known.append(cover)
                    if cover<.8:mistakes.append([ex['key'],a,round(cover,3),[left,right],[u,v]])
            items.append(dict(key=ex['key'],wave=ex['sha'],rollup=row['overview']['speech_breaks'],breaks=row['speech_breaks']))
        stats=dict(group=folder,n=len(items),long=dist(pauses),known=dist(known),known_ge80=total(sum(w>=.8 for w in known),len(known)),misses=mistakes)
        print(folder,len(items),stats['known_ge80'],stats['long'],round(time.perf_counter()-start,1),flush=True)
        (A/(folder+'.json')).write_text(json.dumps(dict(results=stats,items=items),indent=1),'utf8')
if __name__=='__main__':run()
