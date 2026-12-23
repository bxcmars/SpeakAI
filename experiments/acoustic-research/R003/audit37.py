"""Evaluate an ASR-independent stream against known controlled gaps. Keep natural audio unlabeled."""
from measure34 import D, dist, total, sha, np, sys, json, Counter,defaultdict
from article_text34 import parse
from phones37 import evidence
A=D/'ctc37'
def inventory(group,lex):
    if group in ('local','control'):
        for key,r in lex['inputs'].items():
            if group==('local' if key.startswith('R0') else 'control'):
                yield r|dict(key=key,kind=group)
    elif group=='long':
        folder=D/'long35'
        for key,r in json.loads((folder/'manifest.json').read_text('utf8'))['samples'].items():
            yield dict(key='long_'+key,kind='long',sha=r['sha256'],expected_missing=r['drop'],text=(folder/'reference.txt').read_text('utf8'))
    else:
        for part in ('edited','natural'):
            for ex in json.loads((D/(part+'.json')).read_text('utf8')):
                if ex['group']!=group:continue
                if group=='train' and ex['kind'] not in ('intact','skip_sentence','skip_paragraph','repeat','repair','continuous_reading'):continue
                yield ex
def test(group,device,partial):
    lex=json.loads((A/'lexicon.json').read_text('utf8'))
    results={};kinds=defaultdict(list);pending=[];extras=[];miss=[];quiet=[]
    manifest=sha(A/'lexicon.json')
    for ex in inventory(group,lex):
        k=ex['key'];p=A/device/(k+'.npz')
        if not p.exists():pending.append(k);continue
        doc=parse(ex['text'])
        with np.load(p,allow_pickle=False) as z:
            assert str(z['wave'])==ex['sha']
            res=evidence(doc,z['logits'],lex['lex'],lex['V'],float(z['seconds']))
        expected=ex.get('expected_missing')
        report=dict(kind=ex['kind'],wave=ex['sha'],status=res['status'],expected_missing=expected,observed_sparse=res['unsupported_sentences'],
              measured=res['matched'],target=res['expected'],observed=res['observed'],unknown=res['unknown_words'],sentences=len(doc['sentences']),
              weak_streak=res['longest_unsupported_words'],by_sentence=res['sentences'])
        if expected is not None:
            report.update(missed=sorted(set(expected)-set(res['unsupported_sentences'])),extra=sorted(set(res['unsupported_sentences'])-set(expected)))
            extras.extend((k,i) for i in report['extra']);miss.extend((k,i) for i in report['missed'])
            report['kept_total']=sum(w['expected'] for w in res['words'] if doc['words'][w['index']]['sentence'] not in expected)
            report['skipped_total']=res['expected']-report['kept_total']
            report['skipped_hits']=sum(w['support'] or 0 for w in res['words'] if doc['words'][w['index']]['sentence'] in expected)
        kinds[ex['kind']].append(report)
        if group in ('local','control','long'):print(k,res['status'],res['matched'],res['expected'],res['unsupported_sentences'],flush=True)
        results[k]=report
    if pending and not partial and group not in ('control','local'):raise ValueError(pending[:20])
    metrics={}
    for kind,rs in kinds.items():
        positives=[r for r in rs if r['expected_missing'] is not None]
        tp=sum(len(r['expected_missing'])-len(r['missed']) for r in positives)
        fp=sum(len(r['extra']) for r in positives)
        a=sum(len(r['expected_missing']) for r in positives)
        b=sum(r['sentences'] for r in positives)-a
        h=sum(r.get('skipped_hits',0) for r in rs)
        u=sum(r.get('skipped_total',0) for r in rs)
        o=dict(n=len(rs),status=dict(Counter(r['status'] for r in rs)),sparse=sum(len(r['observed_sparse']) for r in rs),
               missing_found=total(tp,a),kept_extras=total(fp,b),spurious_peak_hits=total(h,u),
               support=dist([r['measured']/r['target'] for r in rs if r['target']]),
               exact=total(sum(not r['extra'] and not r['missed'] for r in positives),len(positives)))
        print(kind,len(rs),'sparse',o['sparse'],'known gaps',tp,a,'extras',fp,b,'support med',o['support'].get('p50'),'wrong peaks',h,u,flush=True)
        metrics[kind]=o
    if pending:print('uncached',len(pending),pending[:3])
    if extras or miss:print('miss',miss[:6],'extra',extras[:6])
    out=dict(group=group,device=device,pending=pending,code=sha(D.parent/'phones37.py'),lex=manifest,metrics=metrics,results=results)
    (A/f'{group}_{device}{"_partial" if partial else ""}.json').write_text(json.dumps(out,indent=1,allow_nan=False),'utf8')
if __name__=='__main__':
    for group in sys.argv[2:]:
        if not group.startswith('--'):test(group,sys.argv[1],'--partial' in sys.argv)
