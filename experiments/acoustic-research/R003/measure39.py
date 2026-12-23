"""Evaluate support for playback only. Never inflate coverage by these review-only clips."""
from audit37 import *
from recovery39 import attach,candidate
def main(group,device,partial):
    folder={'train':'full_dev2','holdout':'frozen34'}[group]
    lex=json.loads((A/'lexicon.json').read_text('utf8'))
    found=[];missing=[];invalid=[];masks=[];unsupported=[];pending=[];cases=0
    for ex in inventory(group,lex):
        key=ex['key'];file=A/device/(key+'.npz')
        if not file.exists():pending.append(key);continue
        r=json.loads((D/folder/(key+'.json')).read_text('utf8'))
        if not r.get('overview'):
            invalid.append(key);continue
        cases+=1
        with np.load(file,allow_pickle=False) as z:
            assert str(z['wave'])==ex['sha']==r['wave_sha256']
            ph=evidence(r['document'],z['logits'],lex['lex'],lex['V'],float(z['seconds']))
        r['phonetic_coverage']=ph
        reference_ok=r['overview']['acoustic_words'];location_ok=r['overview']['located_sentences']
        held=attach(r)
        assert reference_ok==r['overview']['acoustic_words'] and location_ok==r['overview']['located_sentences']
        for s in r['sentences']:
            j=s['index']
            if j in ex.get('expected_missing',[]):
                if j in held:unsupported.append([key,j])
            if ex['kind']=='intact':
                c=candidate(r,s)
                if c:
                    lo,hi=c['review_only_seconds']
                    label=ex['aligned_words'][j]['words']
                    l0,l1=label[0][1:];h0,h1=label[-1][1:]
                    masks.append(dict(key=key,sentence=j,clip=[lo,hi],
                        both_centers=bool(lo<=(l0+l1)/2 and hi>=(h0+h1)/2),
                        entire_40ms=bool(lo<=l0+.04 and hi>=h1-.04)))
                else:masks.append(dict(key=key,sentence=j,clip=None))
            if s['reason']=='no_reliable_anchor':
                record=dict(key=key,sentence=j,ctc=ph['sentences'][j] if ph['sentences'] else None,
                       review=s.get('review_only_seconds'),was_missing=j in ex.get('expected_missing',[]))
                (found if j in held else missing).append(record)
    if pending and not partial:raise ValueError(pending[:3])
    pred=[q for q in masks if q['clip']]
    summary=dict(measured=cases,rejected=invalid,pending=len(pending),anchorless=len(found)+len(missing),retrieved=len(found),
        false_on_known_skips=unsupported,eligible_intact=total(len(pred),len(masks)),both_edge_centers=total(sum(q['both_centers'] for q in pred),len(pred)),
        entire_40ms=total(sum(q['entire_40ms'] for q in pred),len(pred)))
    print(group,summary)
    print('added',[(k['key'],k['review']) for k in found][:10],'unchanged',[(k['key'],k['ctc']) for k in missing][:8])
    (A/(group+'_review39'+('_partial' if partial else '')+'.json')).write_text(json.dumps(dict(summary=summary,found=found,missing=missing,tests=masks),indent=1),'utf8')
if __name__=='__main__':main(sys.argv[1],sys.argv[2],'--partial' in sys.argv)
