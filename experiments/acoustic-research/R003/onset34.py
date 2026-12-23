"""Inspect repeated onsets in the development partition using acoustic frames."""
from article_engine34 import *
from frames import read
D=HERE/'passage34'
def run():
    inv={v:k for k,v in V.items()}
    net=Neutral('cuda')
    for d in json.loads((D/'edited.json').read_text('utf8')):
        if d['kind']!='repair' or d['group']!='train':continue
        x=read(D/d['audio']);x=controlled_gain(x)[0];t=Tracks(x,pitch=False)
        q=assemble([(pt,net(x[pt[0]:pt[1]])[0]) for pt in plan(t)],t)
        greedy=q.argmax(1);peaks=np.flatnonzero((greedy!=BLANK)&(greedy!=np.r_[-1,greedy[:-1]]))
        lo,hi=d['events'][0]['range_seconds'];times=peaks*.02+.0125
        p=[(inv.get(z,'?'),round(t,2)) for z,t in zip(greedy[peaks],times) if lo-.025<t<hi+1.05]
        print(d['key'],' '.join(w for w,x0 in p if x0<hi),'|',' '.join(w for w,x0 in p if x0>=hi),
              [(a,b) for a,b in t.silence if lo-1<a<hi+.1],flush=True)
        with (D/(d['key']+'.phones.npz')).open('wb') as f:np.savez(f,times=times,phones=greedy[peaks])
if __name__=='__main__':run()
