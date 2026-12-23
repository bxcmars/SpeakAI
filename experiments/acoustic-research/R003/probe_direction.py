from verify_wave import *
from score import BaseFrames,margin,load_file,A
def inspect():
    model=BaseFrames('cuda')
    weights=dict(np.load(A/'direction.npz'))
    data=[json.loads(x) for x in (OUT/'parts_v3.jsonl').read_text('utf8').splitlines()]
    paths={x[0]:x[1] for key in ('local','control') for x in inputs(key)}
    old=np.load(OUT/'ori.npz')
    ds=old['x'][old['dev']]
    scores=((ds-weights['avg'])/weights['std']).clip(-6,6)@weights['w']+weights['bias']
    print('dev contrasts',np.percentile(scores[:,0]-scores[:,1],[0,1,5,50,99]).round(3))
    for z in data:
        for r in z['segments']:
            start,end=r['source_range_seconds']
            a,_=load_file(paths[z['id']],start,end)
            x,y=[margin(weights,model(v)) for v in [a,a[::-1].copy()]]
            print(z['id'],start,round(x,2),round(y,2),round(x-y,2),r['reason'])
if __name__=='__main__':
    sys.addaudithook(policy)
    inspect()
