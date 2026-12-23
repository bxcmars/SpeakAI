"""Read-only reference exercise. No human scores, no article grade."""
from verify_wave import *
def run_sentences():
    model=Scorer('cuda')
    with (OUT/f'parts_{sys.argv[1]}.jsonl').open('w',encoding='utf8') as f:
        for name in ['local','control']:
            for k,wav,text in inputs(name):
                if k in ('word_van','short_fan','control_unrelated_prompt'):continue
                result=model.sentences(wav,text)
                assert result['official_score'] is None and result['research_score'] is None
                print(json.dumps(dict(id=k,**result),allow_nan=False),file=f)
                print(k,result['reason'],[(r['source_range_seconds'],r['reason'] or r['research_score'],
                    [w['word'] for w in r.get('word_evidence',[]) if w['suggest_replay']]) for r in result['segments']],flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    run_sentences()
