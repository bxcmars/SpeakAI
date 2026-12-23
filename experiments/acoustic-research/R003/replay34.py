"""Reuse stored transcripts only for diagnosing alignment. No ACP or score conclusions."""
from measure34 import *
from article_text34 import parse,align
def run():
    meta,pairs=read_runs('clock_dev1',True)
    tp=Counter();n=Counter();fp=Counter()
    for ex,raw in pairs:
        if 'observed' not in raw or ex['kind'] not in ('repair','repeat','intact'):continue
        doc=parse(ex['text']);obs=raw['observed'];r=align(doc,obs,raw['audio']['seconds'])
        kind=ex['kind'];n[kind]+=1
        for e in r['events']:
            i=min(len(doc['words'])-1,e['before_index']);e['sentence']=doc['words'][i]['sentence']
        if kind=='intact':
            fp.update(e['kind'] for e in r['events'] if e['kind'] in ('possible_repetition','possible_self_correction'))
            continue
        raw['content']=r
        out=event_check(ex,raw)
        tp[kind]+=out['hit']
        if not out['hit']:
            a,b=ex['events'][0]['range_seconds'];i=ex['events'][0]['before']
            print(ex['key'],round(a,2),round(b,2),[(e['kind'],e.get('sentence'),e['heard']) for e in r['events'] if abs(e['sentence']-i)<=1],
               ' '.join(w['text'] for w in obs if a-1.0<=w['start']<=b+1.9))
    print('counts',n,tp,fp)
if __name__=='__main__':run()
