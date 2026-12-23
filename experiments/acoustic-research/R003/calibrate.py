"""Derive calibration weights from official training OOF predictions alone."""
from completeness import *
import csv
def compose(pred,coverage):
    return .8*pred[:,1]*coverage/100+.1*(pred[:,2]+pred[:,3])
def obj(d):return d['MAE']+.18*d['top5']+.08*d['lowMAE']
def pick(truth,sp,p):
    options=[]
    for slope in np.arange(.9,1.201,.01):
        for shift in [-.5,0.,.5]:
            intercept=truth.mean()-slope*p.mean()+shift
            stats=scores(truth,(intercept+slope*p).clip(0,100),sp)
            options.append((obj(stats),slope,intercept,stats))
    return min(options,key=lambda row:row[0])
def fit_all():
    train=data('train')
    y,s,_,_=mask_info('train')
    raw=preds(sets='train')
    options=[]
    for reg in [.001,.01,.05,.1,1.]:
        c=oof(train,reg)
        for key,idx in [('dual',[0,1]),('triple',[2,3]),('joint',[0,1,2,3])]:
            x=raw[idx].mean(0)
            z=compose(x,c)
            objval,g,b,m=pick(y,s,z)
            options.append(dict(name=key,reg=reg,slope=g,intercept=b,objective=objval,**m))
    with open(OUT/'selection.csv','w',newline='') as stream:
        wr=csv.DictWriter(stream,fieldnames=list(options[0]))
        wr.writeheader();wr.writerows(options)
    best=min(options,key=lambda z:z['objective'])
    # Prefer deployment without ZIPA where within 0.1 objective of the best model.
    dual=min((z for z in options if z['name']=='dual'),key=lambda z:z['objective'])
    chosen=dual if dual['objective']<=best['objective']+.1 else best
    print('best',best,'chosen',chosen)
    par=fit(train,np.ones(len(y),bool),chosen['reg'])
    np.savez(OUT/'word_params.npz',**par)
    params={'recipe':chosen,'models':{'dual':[0,1],'triple':[2,3],'joint':[0,1,2,3]}[chosen['name']],'train_mean':float(y.mean())}
    (OUT/'calibration.json').write_text(json.dumps(params,indent=2),'utf8')
    return params
def apply_params(params):
    z=data('test')
    par=dict(np.load(OUT/'word_params.npz'))
    c=apply(par,z['x'],z['lengths'])
    a=preds()[params['models']].mean(0)
    y,s,same,ok=mask_info()
    recipe=params['recipe']
    p=(compose(a,c)*recipe['slope']+recipe['intercept']).clip(0,100)
    np.savez(OUT/'selected.npz',raw=a,completion=c,p=p)
    for name,ind in [('all',s!=''),('same',same),('matched',ok),('matched same',ok&same)]:
        m=scores(y[ind],p[ind],s[ind])
        print(name,summary(m))
if __name__=='__main__':
    import sys
    if 'eval' in sys.argv:apply_params(json.loads((OUT/'calibration.json').read_text()))
    else:fit_all()
