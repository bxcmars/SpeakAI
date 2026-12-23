from corpus import *
import re
def s(x):return np.asarray(x).round(1).tolist()
def tail(y,p,sp):
    m=y<40
    l=p[m]-y[m]
    return dict(n40=int(m.sum()),nsp40=len(set(sp[m])),bias40=float(l.mean()),over40=float(l.clip(0).mean()),mae40=float(abs(l).mean()),under40_60=float((p-y)[(y>=40)&(y<60)].mean()))
def diag():
    rr=load_rows()
    n=Counter((r['speaker'],' '.join(re.findall("[a-z]+",r['reference'].lower()))) for r in rr)
    print('repeat prompts per speaker SO',Counter(n.values()),sum(t*(t-1)//2 for t in n.values()))
    for part in ['train','test']:
        rows=[r for r in rr if (r['part']=='test')==(part=='test')]
        sp=np.array([r['speaker'] for r in rows])
        t=np.stack([r['y'] for r in rows])
        y=t[:,0]
        p=np.load(OUT/('selected3.npz' if part=='test' else 'oof3.npz'))['p']
        d=tail(y,p,sp)
        print(part,summary(d))
        print('y/bin, N, nsp, human, pred p10/50/90, means of acc, fluency, prosody, coverage')
        for l,h in [(0,20),(20,30),(30,40),(40,50),(50,60),(60,70),(70,80),(80,90),(90,101)]:
            m=(y>=l)&(y<h)
            if m.any():print(l,int(m.sum()),len(set(sp[m])),round(y[m].mean(),1),s(np.percentile(p[m],[10,50,90])),s(t[m,1:].mean(0)))
        if part=='train':
            for l,h in [(0,40),(40,50),(50,60),(60,70),(70,80),(80,90),(90,101)]:
                m=(p>=l)&(p<h)
                if m.any():print('score bin',l,len(p[m]),'y',s(np.percentile(y[m],[10,50,90])),'n40',sum(y[m]<40))
            print('n40 by speaker',sorted(Counter(sp[y<40]).values()))
if __name__=='__main__':diag()
