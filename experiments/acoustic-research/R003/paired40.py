"""Paired engineering report. Keep every original row in its own group, including prior withholds."""
from measure34 import *
from passage_records import word_window,require_research
from rated40 import descriptors,FIELDS
from frames import sha
from collections import Counter
def performance(pairs):
    coverage=[];support=[];full=0;notes=0;quiet=[];restores=[];disputes=[];sparse=[]
    counts=Counter();equipment=Counter();feature_count=Counter()
    for e,r in pairs:
        require_research(r)
        o=r.get('overview',{});w=len(r['document']['words']);n=len(r['document']['sentences'])
        coverage.append([o.get('located_sentences',0),n]);support.append([o.get('acoustic_words',0),w])
        full+=int(o.get('located_sentences')==n)
        notes+=len(r.get('review_only_sentences',[]))
        if r.get('interference_check',{}).get('applied'):restores.append(e['key'])
        counts.update(o.get('events',{}))
        equipment[r['state']]+=1
        if 'phonetic_coverage' not in r:continue
        if r['phonetic_coverage']['unsupported_sentences']:sparse.append(e['key'])
        fields=descriptors(r)
        if fields:feature_count.update(k for k,v in fields.items() if v is not None)
        for s in r['sentences']:
            if 'review_only_seconds' in s:
                assert s['source_range_seconds'] is None and not s['acoustic_words'] and s['research_score'] is None
        for c in r['independent_skip_cues']:
            if c['cue']!='phones_sparse':disputes.append([e['key'],c['cue'],c['observed_ordered_hits'],c['expected_phones']])
    return dict(n=len(pairs),states=dict(equipment),located_sentences=total(*np.sum(coverage,0)),
                acoustic_words=total(*np.sum(support,0)),all_sentence_location=total(full,len(pairs)),review_only=notes,
                corrected=restores,content_hints=dict(counts),sparse_phones=sparse,skip_hints_needing_review=disputes,features=dict(feature_count))
def replay_check(ex,r,stats):
    for src in ex['aligned_words']:
        k=src['index'];s=r['document']['sentences'][k]
        ref=[normalize(y['text']) for y in r['document']['words'][s['first']:s['stop']]]
        g=src['words'];tg=[normalize(x[0]) for x in g]
        for i,j in paired(ref,tg,set()):
            if i is None or j is None or ref[i]!=tg[j]:continue
            ix=i+s['first'];stats['all']+=1
            l=r['content']['links'][ix]
            if l['mode']!='matched':continue
            stats['same_text']+=1
            w=word_window(r,ix)
            if not w:continue
            a,b=g[j][1:];stats['eligible']+=1
            stats['center']+=int(w[0]<=(a+b)/2<=w[1])
            stats['whole_word_40ms']+=int(w[0]<=a+.04 and w[1]>=b-.04)
def run(partial):
    _,old=read_runs('frozen34')
    _,new=read_runs('final40',partial)
    assert partial or len(new)==len(old)==358
    mapping={e['key']:r for e,r in old};output={}
    for corpus in ('natural','edited'):
        ctr=[];chg=Counter();score_diff=[];control=Counter();replays=Counter();states=Counter()
        rows=[(e,r) for e,r in new if (e['kind']=='continuous_reading')==(corpus=='natural')]
        if not rows:continue
        baseline=[(e,mapping[e['key']]) for e,r in rows]
        if corpus=='natural':assert len({e['text'] for e,r in rows})==1
        for e,r in rows:
            q=mapping[e['key']]
            assert r['wave_sha256']==q['wave_sha256']==e['sha'] and r['document']['text_sha256']==q['document']['text_sha256']
            a=q.get('overview',{}).get('acoustic_words',0);b=r.get('overview',{}).get('acoustic_words',0)
            chg['more_words' if b>a else 'fewer_words' if a>b else 'unchanged_words']+=1
            tags=dict(adjusted=r.get('interference_check',{}).get('applied'),review=r.get('review_only_sentences'),
                boundary=r.get('boundary_adjustments'),contraction=r.get('contextual_spoken_forms'),pause=r.get('pause_adjustments'))
            states.update(k for k,v in tags.items() if v)
            def scores(z):
                return {(v['first'],v['stop']):v['research_score'] for v in z['segments'] if v['research_score'] is not None}
            p=scores(q);x=scores(r)
            delta=[abs(p[i]-x[i]) for i in p.keys()&x.keys()]
            score_diff.extend(delta)
            chg['windows_added']+=len(x.keys()-p.keys());chg['windows_lost']+=len(p.keys()-x.keys())
            chg['windows_changed']+=sum(v>.0001 for v in delta)
            if any(tags.values()) or a!=b or max(delta,default=0)>0:
                ctr.append(dict(key=e['key'],before=a,after=b,changes=[k for k,v in tags.items() if v],max_delta=max(delta,default=None)))
            if corpus=='edited':
                v=event_check(e,r);base=event_check(e,q)
                control['initial_target_hits']+=base['hit'];control['current_target_hits']+=v['hit'];control['total']+=1
                control['edit_hits']+=v['hit'] and e['kind']!='intact';control['edit_total']+=e['kind']!='intact'
                control['false_credits']+=v.get('erroneous_acoustic_words',0)
                for s in r['sentences']:
                    missing=s['index'] in e['expected_missing']
                    seen=s['source_range_seconds'] is not None
                    phone=s['index'] in r['phonetic_coverage']['unsupported_sentences']
                    if missing:
                        control['skips']+=1;control['unlocated_correct']+=not seen
                        control['skips_with_credit']+=bool(s['acoustic_words'])
                        control['skip_sparse_phones']+=phone
                    else:
                        control['non_skips']+=1;control['unlocated_in_error']+=not seen
                        control['non_skip_sparse_phones']+=phone
                if 'replay_hit' in v:
                    control['adjacent_replay_hits']+=v['replay_hit'];control['adjacent_replay_all']+=1
                if e['kind']=='intact':replay_check(e,r,replays)
        res=dict(initial=performance(baseline),current=performance(rows),coverage_change=dict(chg),touched=dict(states),
             common_score_delta=dist(score_diff),edited_checks=dict(control),word_replays=dict(replays),reviewed=ctr)
        output[corpus]=res
        print(corpus,len(rows),dict(chg),dict(states),dict(control),dict(replays),res['common_score_delta'],flush=True)
    output['notes']=dict(partial=partial,independent=False,full_article_MAE=None,model_sha=sha(D/'protocol40.json'))
    (D/('paired40_partial.json' if partial else 'paired40.json')).write_text(json.dumps(output,indent=1,allow_nan=False),'utf8')
if __name__=='__main__':run('--partial' in sys.argv)
