"""Review new edge evidence with cached contrast controls and only affected natural/edited utterances."""
from reading40 import Reader,signature
from lab34 import atomic,validate
from conditions39 import CASES,C,D,sha,read,interfere,events,local,read_runs,dist,json,sys
import numpy as np
def run():
    dest=D/'boundary40';dest.mkdir(exist_ok=True)
    api=Reader('cuda');data=[];ref=[]
    for folder in ('full_dev2','frozen34'):
        for ex,r in read_runs(folder)[1]:
            k=ex['key']
            if k not in ('n035','n061','n070','n189','n232','LXC_repair','n006'):continue
            p=D/ex['audio'];assert sha(p)==ex['sha']
            for name in ([k,k+'_perturbed'] if k in ('LXC_repair','n006') else [k]):
                out=dest/(name+'.json')
                if not out.exists():
                    if name==k:u=api.read(p,ex['text'])
                    else:
                        y,g=interfere(read(p),CASES[k])
                        u=api.process(y,ex['text'])
                    validate(u);atomic(out,u)
                else:u=json.loads(out.read_text('utf8'))
                assert u['code']==signature()
                v=r if name==k else json.loads((C/'cuda'/(k+'.json')).read_text('utf8'))
                d=local(u);b=local(v);a=local(r)
                rec=dict(name=name,initial=len(b),now=len(d),same_support=(d.keys()==b.keys()),events_same=events(u)==events(v),
                         original_coverage=v['overview']['acoustic_words'],coverage=u['overview']['acoustic_words'],edits=u['boundary_adjustments'],
                         before_vs_clean=dist([abs(a[i]-b[i]) for i in a.keys()&b.keys()]),after_vs_clean=dist([abs(a[i]-d[i]) for i in a.keys()&d.keys()]))
                data.append(rec)
                print(name,len(rec['edits']),rec['same_support'],rec['events_same'],rec['original_coverage'],rec['coverage'],
                        rec['before_vs_clean'].get('hi'),rec['after_vs_clean'].get('hi'),flush=True)
    atomic(dest/'delta.json',data)
if __name__=='__main__':run()
