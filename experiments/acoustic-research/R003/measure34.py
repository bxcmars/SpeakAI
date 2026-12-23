"""Article engineering checks. Do not infer assessment accuracy from this report."""
from frames import *
from article_text34 import paired,normalize
from collections import Counter,defaultdict
import sys
D=OUT/'passage34'
def dist(values):
    v=np.asarray([x for x in values if x is not None],float)
    if not len(v):return dict(n=0)
    return dict(n=len(v),mean=round(float(v.mean()),5),p50=round(float(np.median(v)),5),p95=round(float(np.percentile(v,95)),5),
                lo=round(float(v.min()),5),hi=round(float(v.max()),5))
def fraction(a,b):return round(float(a/b),6) if b else None
def total(a,b):return dict(n=int(a),all=int(b),rate=fraction(a,b))
def audit_clock(ex,row):
    doc=row['document'];heard=row.get('observed',[]);links=row.get('content',{}).get('links',[])
    result=defaultdict(list);markers=Counter()
    for src in ex['aligned_words']:
        k=src['index'];s=doc['sentences'][k]
        w=[normalize(y['text']) for y in doc['words'][s['first']:s['stop']]]
        g=src['words'];z=[normalize(x[0]) for x in g]
        markers['source_words']+=len(w)
        for i,j in paired(w,z,set()):
            if i is None or j is None or w[i]!=z[j]:continue
            ix=i+s['first'];markers['textgrid_matched']+=1
            if not links or links[ix]['mode']!='matched':continue
            h=heard[links[ix]['observed']]
            lo=g[j][1];hi=g[j][2];middle=.5*(lo+hi)
            markers['aligned']+=1
            result['start_error'].append(abs(h['start']-lo));result['end_error'].append(abs(h['end']-hi))
            result['asr_center_error'].append(abs((h['start']+h['end'])/2-middle))
            if 'first_peak_s' in h:
                point=(h['first_peak_s']+h['last_peak_s'])/2
                markers['with_ctc']+=1
                result['phone_center_error'].append(abs(point-middle))
                result['paired_asr_center_error'].append(abs((h['start']+h['end'])/2-middle))
                if lo-.04<=point<=hi+.04:markers['phone_center_within_40ms']+=1
            if 'acoustic_replay' in links[ix]:
                a,b=links[ix]['acoustic_replay']
                markers['with_replay']+=1
                if a<=middle<=b:markers['replay_contains_center']+=1
                if a<=lo+.04 and b>=hi-.04:markers['replay_covers_word_40ms']+=1
                result['replay_duration'].append(b-a)
        pred=row['sentences'][k]['source_range_seconds'] if row['sentences'] else None
        if pred and g:
            markers['sentences']+=1
            if pred[0]<=(g[0][1]+g[0][2])/2 and pred[1]>=(g[-1][1]+g[-1][2])/2:markers['both_edge_centers']+=1
            result['start_word_cropped_by'].append(max(0.,pred[0]-g[0][1]))
            result['end_word_cropped_by'].append(max(0.,g[-1][2]-pred[1]))
    return markers,result
def event_check(ex,row):
    k=ex['kind']
    missing=ex['expected_missing']
    located=[s['index'] for s in row['sentences'] if s['source_range_seconds'] is not None]
    found=[i for i in range(14) if i not in located]
    issues=row.get('content',{}).get('events',[])
    out=dict(key=ex['key'],kind=k,missing=missing,detected_missing=found,extras=sorted(set(found)-set(missing)),
        expected_localized=(found==missing),missed=sorted(set(missing)-set(found)),alert_counts=dict(Counter(u['kind'] for u in issues)))
    if k=='intact':
        out['hit']=bool(found==missing)
        return out
    if k in ('skip_sentence','skip_paragraph','lost_start','lost_end'):
        target='possible_paragraph_skip' if len(missing)>1 else 'possible_sentence_skip'
        refs=[y for j in missing for s in [row['document']['sentences'][j]] for y in range(s['first'],s['stop'])]
        checks=[z for z in issues if z['kind']==target and z['reference_indices']==refs]
        out.update(correct_alert=bool(checks),hit=bool(checks and found==missing))
        out['erroneous_acoustic_words']=sum(row['sentences'][v]['acoustic_words'] for v in missing if row['sentences'])
        # Does neighbouring context include both the last audible word and the next one, where present?
        points=[]
        for sr in ex['aligned_words']:
            a=sr['index'];w=sr['words']
            if a==missing[0]-1:points.append(sum(w[-1][1:])/2)
            if a==missing[-1]+1:points.append(sum(w[0][1:])/2)
        out['replay_hit']=bool(points and any(all(a<=p<=b for p in points) for a,b in [v['replay_seconds'] for v in checks]))
    elif k in ('repeat','repair'):
        spec=ex['events'][0];a,b=spec['range_seconds'];target='possible_repetition' if k=='repeat' else 'possible_self_correction'
        matches=[z for z in issues if z['kind']==target and z.get('sentence')==spec['before']]
        def overlap(x):
            l,r=x['replay_seconds'];return max(0.,min(r,b)-max(l,a))/(b-a)
        best=max([overlap(z) for z in matches]+[0.])
        out.update(hit=bool(best>=.5),replay_fraction=round(best,4),correct_alert=bool(matches))
    elif k=='long_pause':
        a,b=ex['events'][0]['range_seconds']
        win=[z for z in row['transitions'] if z['following']==7 and z['previous']==6]
        cover=0.;quiet=0.
        for z in win:
            quiet=z['quiet_seconds'];l,r=z['quiet_range_seconds'] or [0.,0.]
            cover=max(0.,min(r,b)-max(a,l))/(b-a)
        out.update(quiet=quiet,hit=bool(cover>=.90),covered=round(cover,4))
    return out
def read_runs(folder,partial=False):
    path=D/folder
    meta=json.loads((path/'config.json').read_text('utf8'));records=[]
    for dataset,digest in meta['datasets'].items():
        manifest=D/(dataset+'.json')
        assert sha(manifest)==digest
        for ex in json.loads(manifest.read_text('utf8')):
            if meta['group']!='all' and meta['group']!=ex['group']:continue
            if meta['kinds'] and ex['kind'] not in meta['kinds']:continue
            src=path/(ex['key']+'.json')
            if partial and not src.is_file():continue
            row=json.loads(src.read_text('utf8'))
            assert row['code']==meta['versions'] and row['wave_sha256']==ex['sha']
            assert row['whole_score'] is row['official_score'] is row['research_score'] is None
            records.append((ex,row))
    return meta,records
def analyze(folder,partial=False):
    meta,pairs=read_runs(folder,partial)
    clocks=defaultdict(list);markers=Counter();controls=[]
    outputs={}
    for ex,row in pairs:
        if ex['kind']=='intact':
            count,values=audit_clock(ex,row)
            markers.update(count)
            for k,l in values.items():clocks[k].extend(l)
        if 'expected_missing' in ex:controls.append(event_check(ex,row))
    for kind in sorted(set(ex['kind'] for ex,row in pairs)):
        items=[(ex,row) for ex,row in pairs if ex['kind']==kind]
        scoreable=Counter();alarms=Counter();reasons=Counter();acoustic=[];match=[];sources=Counter()
        for ex,row in items:
            scoreable[row['state']]+=1
            doc=row['document'];n=len(doc['words'])
            overview=row.get('overview',{})
            alarms.update(overview.get('events',{}))
            sources.update(e['source'] for e in row.get('content',{}).get('events',[]))
            reasons.update(overview.get('fragment_withheld',{}))
            match.append(overview.get('matched_words',0)/n)
            acoustic.append(overview.get('acoustic_words',0)/n)
        ctr=[v for v in controls if v['kind']==kind]
        def pair(fn):return total(sum(fn(y,r) for y,r in items),len(items))
        data=dict(records=len(items),speakers=len(set(e['speaker'] for e,_ in items)),
             state=dict(scoreable),alarms=dict(alarms),event_sources=dict(sources),withheld=dict(reasons),
             full_sentence_location=pair(lambda y,r:r.get('overview',{}).get('located_sentences')==len(r['document']['sentences'])),
             fully_acoustic=pair(lambda y,r:r.get('overview',{}).get('acoustic_coverage')==1.),
             text_match_distribution=dist(match),acoustic_word_coverage_distribution=dist(acoustic),
             located_sentences=total(sum(r.get('overview',{}).get('located_sentences',0) for _,r in items),sum(len(r['document']['sentences']) for _,r in items)),
             acoustic_words=total(sum(r.get('overview',{}).get('acoustic_words',0) for _,r in items),sum(len(r['document']['words']) for _,r in items)),
             valid_fragments=total(sum(r.get('overview',{}).get('valid_fragments',0) for _,r in items),sum(len(r['segments']) for _,r in items)),
             segment_summary=dist([z['research_score'] for _,r in items for z in r['segments'] if z['research_score'] is not None]),
             elapsed=dist([r.get('elapsed_seconds') for _,r in items]),duration=dist([e['seconds'] for e,_ in items]),
             with_pitch=pair(lambda y,r:r.get('overview',{}).get('prosody',{}).get('median_hz') is not None),
             with_tempo=pair(lambda y,r:r.get('overview',{}).get('pace',{}).get('words_per_minute') is not None),
             joins=total(sum(int(e['anchored']) for _,r in items for e in r.get('joins',[])),sum(len(r.get('joins',[])) for _,r in items)))
        if ctr:
            data.update(hits=total(sum(c['hit'] for c in ctr),len(ctr)),exact_missing=total(sum(c['expected_localized'] for c in ctr),len(ctr)),
              failures=[q['key'] for q in ctr if not q['hit']],erroneous_acoustic_words=sum(q.get('erroneous_acoustic_words',0) for q in ctr),
              replay_hits=total(sum(q.get('replay_hit',False) for q in ctr),sum('replay_hit' in q for q in ctr)))
        outputs[kind]=data
        print(kind,len(items),'hit',data.get('hits',{}).get('n'),'replay',data.get('replay_hits',{}).get('n'),'located',data['located_sentences']['rate'],
            'text',round(np.mean(match),3),'acoustics',data['acoustic_words']['rate'],'fail',data.get('failures',[])[:3],flush=True)
    output=dict(config=meta,partial=partial,metrics=outputs,events=controls,markers=dict(markers),times={k:dist(v) for k,v in clocks.items()})
    if markers:print('clock',dict(markers),{k:v['p95'] for k,v in output['times'].items() if v['n']},flush=True)
    (D/(folder+('_partial' if partial else '')+'_metrics.json')).write_text(json.dumps(output,indent=1,allow_nan=False),'utf8')
    return output
if __name__=='__main__':analyze(sys.argv[1],'--partial' in sys.argv)
