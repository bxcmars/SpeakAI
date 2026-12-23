"""No whole-score conclusions are available from clip stability tests."""
from stability35 import differences,json,np,sys
from stability40 import D,ST,CASES
def load(file):return json.loads(file.read_text('utf8'))
def aggregate(rows):
    return dict(comparisons=len(rows),local_score_comparisons=sum(s['local_slots'] for s in rows.values()),
      endpoint_comparisons=sum(s['replay_endpoints'] for s in rows.values()),
      max_delta=max((r['max_score_delta'] for r in rows.values() if r['max_score_delta'] is not None),default=None),
      max_endpoint_error=max((r['max_endpoint_delta'] for r in rows.values() if r['max_endpoint_delta'] is not None),default=None),
      altered_decisions=sum(not r['same_decisions'] for r in rows.values()),
      local_checks_pass=bool(rows and all(r['local_checks_pass'] for r in rows.values())),
      failures={k:v for k,v in rows.items() if not v['local_checks_pass']})
def main(partial=False):
    readings={};suite={}
    for dev in ('cpu','cuda'):
        vals={}
        for wave in range(5):
            for k in CASES:
                p=ST/f'{dev}_{wave}_{k}.json'
                if partial and not p.exists():continue
                vals[wave,k]=load(p)
        readings[dev]=vals
        if not vals:continue
        comparisons={f'{w}_{k}':differences(vals[0,k],v,'identity') for (w,k),v in vals.items() if w>0}
        item=dict(completed=len(vals),same_file_in_reordered_queue=aggregate(comparisons),batches=[])
        if (ST/f'{dev}_batch.json').is_file():
            for b in load(ST/f'{dev}_batch.json'):
                item['batches'].append(dict(batch=b['batch'],entries=len(b['entries']),max_delta=b['max_delta'],same=b['same'],
                        passed=bool(b['entries'] and b['same'] and b['max_delta']<=.1)))
        suite[dev]=item
        print(dev,len(vals),'same audio',item['same_file_in_reordered_queue'],'batch',[(q['batch'],round(q['max_delta'],6),q['same']) for q in item['batches']])
    cross={}
    for k,v in readings['cpu'].items():
        if k in readings['cuda']:cross[f'{k[0]}_{k[1]}']=differences(v,readings['cuda'][k],'device')
    suite['cpu_cuda']=aggregate(cross);print('cross',str(suite['cpu_cuda'])[:740])
    suite['conclusion']=dict(full_sequence_verified=bool(not partial and set(readings['cuda'])==set(readings['cpu']) and len(readings['cpu'])==5*len(CASES)),
        scores_are_only_local=True,article_score_checks_pass=None,article_grade=None)
    drift={}
    for k,v in readings['cpu'].items():
        if k in readings['cuda']:
            for name,f in v['features'].items():
                other=readings['cuda'][k]['features'][name]
                if f is not None and other is not None:drift[name]=max(drift.get(name,0.),abs(f-other))
                elif f!=other:drift[name+'_availability_changed']=True
    suite['observational_feature_max_differences']=drift
    (ST/('comparison-partial.json' if partial else 'comparison.json')).write_text(json.dumps(suite,indent=1,allow_nan=False),'utf8')
if __name__=='__main__':main('--partial' in sys.argv)
