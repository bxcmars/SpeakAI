from r002 import *
x,y,s=prepare(sets[0])
u,t,g=prepare(sets[2])
dev,dt,dg=prepare(sets[1])
res=[]
for seed in range(10):
    mask=np.isin(s,np.random.default_rng(seed).permutation(np.unique(s))[:24])
    teacher=model(x[mask],y[mask],s[mask])
    pool=x[~mask]
    votes=np.array([tree.predict(pool) for tree in teacher.estimators_])
    conf=votes.std(0)
    labels=votes.mean(0)
    band=np.digitize(labels,[60,70,80,90])
    strat=np.zeros(len(labels),dtype=bool)
    for b in np.unique(band):
        j=band==b
        strat[j]=conf[j]<=np.median(conf[j])
    for name,keep in [('strat',strat),('all',np.ones(len(labels),bool))]:
        student=model(x[mask],y[mask],s[mask],(pool[keep],labels[keep],s[~mask][keep]))
        yy=y[~mask][keep]
        res.append([name,seed,keep.sum(),(yy<60).mean(),np.mean(abs(labels[keep]-yy)),*metrics(student.predict(dev),dt,dg),*metrics(student.predict(u),t,g)])
for name in ['strat','all']:
    rows=np.array([r[1:] for r in res if r[0]==name])
    print(name,rows.mean(0).round(4))
    np.savetxt(out/('r002'+name+'.csv'),rows,delimiter=',',header='seed,count,lowFraction,pseudoMAE,devMAE,devPCC,devWorst,devLowBias,testMAE,testPCC,testWorst,testLowBias')
