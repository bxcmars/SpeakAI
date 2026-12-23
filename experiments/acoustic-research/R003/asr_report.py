"""Only the six local cases have a scripted true reading. Report external deviations as such."""
from asr_bench import *
from praatio import textgrid
import csv
from functools import lru_cache
@lru_cache(maxsize=400)
def tiers(key):
    person,k=key.split('_',1)
    p=CFG/'corpus'/person/(k+'.TextGrid')
    entries=textgrid.openTextgrid(str(p),includeEmptyIntervals=False).getTier('words').entries
    return [b.Word(''.join(b.tokens(z.label)),z.start,z.end) for z in entries if b.tokens(z.label)]
def analysis(key,part,expected):
    path=OUT/f'asr_{key}_{part}.jsonl'
    if not path.exists():return
    records=[json.loads(x) for x in path.read_text('utf8').splitlines()]
    if len(records)!=expected:return
    if len({r['id'] for r in records})!=expected:raise ValueError(path)
    edits=[inspect(r) for r in records]
    e,n=np.sum(edits,axis=0)
    result=dict(n=len(records),references=int(n),errors=int(e),rate=float(e/n),exact=int(sum(m==0 for m,_ in edits)),
          latency_median=float(np.median([r['elapsed'] for r in records])))
    if part=='arctic':
        times=[];count=0
        for r in records:
            ref=tiers(r['id'])
            count+=len(ref)
            words=[b.Word(**v) for v in r['words']]
            for status,i,j in b.align([v.text for v in ref],words):
                if status!='matched' or not words[j].has_interval(r['duration']):continue
                h=ref[i];w=words[j]
                times.append((w.start-h.start,w.end-h.end,(w.start+w.end-h.start-h.end)/2))
        if times:
            a=np.array(times)
            result.update(alignable=len(times),tier_word_count=count,timing_coverage=len(times)/count,
                timing_MAE=np.abs(a).mean(0).tolist(),timing_bias=a.mean(0).tolist(),error_p90=np.percentile(abs(a),90,axis=0).tolist())
    if part=='local':
        ann=b.read_annotations(LOCAL/'data/asr/R02-word-boundaries.csv',{r['id']:r['duration'] for r in records})
        for r in records:
            words=[b.Word(**v) for v in r['words']]
            m=b.evaluate(r['id'],words,r['duration'],ann[r['id']])
            if r['id']=='R02':result['R02_timing']=m['annotated_boundaries']
            result[r['id']]={'deletions':m['word_errors']['deleted'],'aloud':m['aloud']['status'],'repeats':len(m['repetitions']),'wer':m['wer']}
    return result
def compare(engines):
    report={}
    for name in engines:
        data={}
        for group,total in [('local',6),('arctic',336),('epa',114)]:
            a=analysis(name,group,total)
            if not a:continue
            data[group]=a
            print(name,group,a['n'],a['errors'],a['references'],round(a['rate'],4),a['exact'],np.round(a.get('timing_MAE',[]),4),flush=True)
        report[name]=data
    (OUT/'asr_compare.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
    return report
if __name__=='__main__':compare(sys.argv[1:] or ['base','para','robust_bf','med_int8'])
