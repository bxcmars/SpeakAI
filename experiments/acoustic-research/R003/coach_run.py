"""Actual reading entry check on local human readings and technical fixtures."""
from verify_wave import *
from coach import Coach
from score import split_text
def main(label):
    model=Coach('cuda')
    with (OUT/('coach_'+label+'.jsonl')).open('w',encoding='utf8') as f:
        for name in ['local','control']:
            for k,wav,text in inputs(name):
                row=model.sentences(wav,text) if split_text(text) else model.score(wav,text)
                assert row['official_score'] is None
                if 'segments' in row:
                    assert row['research_score'] is None and not any(r['official_score'] for r in row['segments'])
                for issue in row.get('content',{}).get('issues',[]):
                    if issue['replay_seconds']:
                        a,b=issue['replay_seconds']
                        assert 0<=a<b
                print(json.dumps(dict(id=k,**row),allow_nan=False),file=f,flush=True)
                print(k, row['state'],[z['research_score'] for z in row['segments']] if 'segments' in row else row['reason'] or row['research_score'],
                    [(i['kind'],i['reference'] or i['heard']) for i in row.get('content',{}).get('issues',[])][:6],flush=True)
if __name__=='__main__':
    sys.addaudithook(policy)
    main(sys.argv[1])
