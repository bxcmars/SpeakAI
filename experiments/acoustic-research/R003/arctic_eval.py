"""Score word review proposals and acoustic anchor timing against external TextGrid labels.
SpeechOcean word accuracy and L2-ARCTIC S/D are different endpoints."""
from corpus import *
from align import V,words
from praatio import textgrid
from collections import defaultdict
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import spearmanr
import re,sys
D=OUT/'external/l2arctic'
def human(r):
    path=D/'corpus'/r['speaker']/(r['prompt']+'.TextGrid')
    assert sha(path)==r['annotation_sha']
    grid=textgrid.openTextgrid(str(path),includeEmptyIntervals=False)
    w=grid.getTier('words').entries
    ph=defaultdict(list)
    unassigned=Counter()
    for p in grid.getTier('phones').entries:
        tokens=[x.strip().upper() for x in p.label.split(',')]
        state=tokens[-1] if len(tokens)>1 else 'C'
        symbol=re.sub('[012]','',tokens[0])
        if state=='A':unassigned['additions']+=1;continue
        if symbol not in V:
            unassigned['pause' if symbol in ('SIL','SP','SPN') else 'unknown']+=1
            continue
        idx=[i for i,t in enumerate(w) if t.start<=.5*(p.start+p.end)<t.end]
        if len(idx)!=1 or state not in ['C','S','D']:
            unassigned['unplaced']+=1
            continue
        ph[idx[0]].append((symbol,state!='C',p.start,p.end))
    return w,ph,unassigned
def summary(a):
    if not a:return {}
    x=np.asarray(a)
    y=x[:,0]
    return dict(n=len(a),error=int(y.sum()),rate=float(y.mean()),auc=float(roc_auc_score(y,x[:,1])) if len(set(y))>1 else None,
        AP=float(average_precision_score(y,x[:,1])) if y.sum() else None)
def compare(rows,results,prompts):
    counts=Counter()
    human_words=[];human_phones=[];diff=[];utter=[];touch=[];timing=[];word_cover=[];peaks=[];person=defaultdict(list)
    for r in rows:
        key=r['id'];out=results[key]
        w,ph,rest=human(r)
        counts.update(rest)
        counts['words']+=len(w);counts['phone_slots']+=sum(map(len,ph.values()))
        if words(prompts[r['group']][r['prompt']])!=words(r['text']):counts['transcript_diff']+=1
        if out['research_score'] is None:
            counts['abstain_'+str(out['reason'])]+=1
            continue
        counts['emitted']+=1
        pc=[z[1] for p in ph.values() for z in p]
        pair=(float(np.mean(pc)),float(out['research_score']))
        utter.append(pair);person[r['speaker']].append(pair)
        mr=out['word_evidence']
        left=[''.join(words(x.label)) for x in w]
        right=[''.join(words(x['word'])) for x in mr]
        if left!=right:
            counts['nonidentical_words']+=1
            continue
        counts['exact_sentences']+=1
        for j,(m,t) in enumerate(zip(mr,w)):
            a,b=m['replay_seconds']
            center=.5*(t.start+t.end)
            overlap=max(0,min(b,t.end)-max(a,t.start))
            word_cover.append(overlap/(t.end-t.start))
            timing.append(abs(.5*(m['first_peak_s']+m['last_peak_s'])-center))
            touch.append(a<=center<=b)
            if not ph[j]:continue
            target=bool(any(x[1] for x in ph[j]))
            human_words.append((target,out['word_risk'][j],m['suggest_replay']))
            pred=[p for p in out['phones'] if p['word']==j]
            if [z[0] for z in ph[j]]!=[z['p'] for z in pred]:
                counts['nonidentical_phone_words']+=1
                continue
            for (_,y,start,end),z in zip(ph[j],pred):
                human_phones.append((y,z['risk']))
                diff.append(abs(z['t']-(start+end)/2))
                peaks.append(start-.02<=z['t']<=end+.02)
    q=summary(human_words)
    flags=np.asarray(human_words)[:,2].astype(bool)
    y=np.asarray(human_words)[:,0]
    q.update(flagged=int(flags.sum()),correct=int(y[flags].sum()),precision=float(y[flags].mean()) if flags.any() else None,recall=float(y[flags].sum()/y.sum()) if y.sum()>0 else None)
    centers=np.stack([np.mean(x,axis=0) for x in person.values()])
    def assoc(p):
        x,y=np.array(p).T
        return float(spearmanr(-x,y).statistic)
    return dict(n=len(rows),speakers=len(person),counts=dict(counts),words=q,phones=summary(human_phones),
       replay_contains_center=float(np.mean(touch)),replay_mean_word_coverage=float(np.mean(word_cover)),
       word_center_error_median_p90=np.percentile(timing,[50,90]).tolist(),
       phone_peak_in_interval_20ms=float(np.mean(peaks)),phone_error_median_p90=np.percentile(diff,[50,90]).tolist(),
       minus_SD_fraction_vs_score_spearman=assoc(utter),speaker_mean_spearman=assoc(centers) if len(person)>=5 else None)
def main(tag):
    rows=json.loads((D/'corpus.json').read_text('utf8'))
    prompts=json.loads((D/'locked.json').read_text('utf8'))['selection']
    data=[json.loads(z) for z in (OUT/f'arctic_{tag}.jsonl').read_text('utf8').splitlines()]
    rr={r['id']:r for r in data}
    assert len(data)==len(rr)==len(rows)==336 and all(z['official_score'] is None for z in data)
    out={}
    for field,levels in [('all',['all']),('group',['train','holdout']),('l1',sorted({r['l1'] for r in rows}))]:
        for label in levels:
            subset=rows if field=='all' else [r for r in rows if r[field]==label]
            res=compare(subset,rr,prompts)
            out[label]=res
            print(label,res['n'],res['counts']['emitted'],res['words']['n'],res['phones']['n'],'AP',round(res['words']['AP'],3),round(res['phones']['AP'],3),'rank',round(res['minus_SD_fraction_vs_score_spearman'],3))
    (OUT/f'arctic_audit_{tag}.json').write_text(json.dumps(out,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':main(sys.argv[1])
