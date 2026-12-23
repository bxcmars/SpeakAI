"""Development-set ablations, plus an explicit locked evaluation command."""
from folds import *
NCV=OUT/'cleanfolds'
def collect(rows,folder,j):
    with np.load(folder/f'oof{j}.npz') as a:
        assert list(a['ids'])==[r['id'] for r in rows]
        return a['pred']
def sample_data(rows,j,src='train',neutral=True):
    zz=bool(recipes[j][0])
    cov=('neutral_' if neutral else 'phone_')+src
    fname=('nz_' if neutral else 'zu_')+src+'.npz'
    return pack(rows,getextra(cov),fname if zz else None,'neutral' if neutral else 'units')
def run_new(j,rows,fold):
    _,kind,weight,seed,epochs=recipes[j]
    d=sample_data(rows,j)
    pred=np.zeros_like(d['y'])
    for k in range(5):
        tr=np.where(fold!=k)[0];te=np.where(fold==k)[0]
        assert not set(d['sp'][tr])&set(d['sp'][te])
        dest=NCV/f'net{j}_{k}.pt'
        if not (dest.exists() and dest.with_suffix('.dev.npy').exists()):
            fit_units(d,tr,te,dest,seed+100*k,weight,epochs,kind,select=False)
        pred[te]=np.load(dest.with_suffix('.dev.npy'))
    np.savez(NCV/f'oof{j}.npz',pred=pred,ids=d['ids'],fold=fold)
    print('OOF',j,summary(scores(d['y'][:,0],pred[:,0],d['sp'])),flush=True)
def report(rows,pred,which='test'):
    y=np.array([r['y'] for r in rows])[:,0]
    sp=np.array([r['speaker'] for r in rows])
    olddata=old()
    mask=np.array([eligible(olddata[r['id']]) for r in rows])
    orig=np.array([olddata[r['id']]['predictions'].get('overall',0.) for r in rows])
    for k,a in pred.items():
        print(k,which,summary(scores(y,a[:,0],sp)))
        print(k,'same',summary(scores(y[mask],a[mask,0],sp[mask])))
    print('old same',summary(scores(y[mask],9.907456777974403+.9063334977086515*orig[mask],sp[mask])))
def predict_test(folder,rows,ids,neutral=True):
    preds={}
    for j in ids:
        d=sample_data(rows,j,'test',neutral)
        out=[]
        for k in range(5):
            net=load_unit(folder/f'net{j}_{k}.pt')
            out.append(unit_predict(net,d,np.arange(len(rows))))
        preds[str(j)]=np.mean(out,axis=0)
    np.savez(folder/'test_replay.npz',ids=[r['id'] for r in rows],**preds)
    preds['combo']=np.mean(list(preds.values()),axis=0)
    report(rows,preds)
if __name__=='__main__':
    import sys
    act=sys.argv[1]
    test=act.endswith('test')
    rows=[r for r in load_rows() if (r['part']=='test')==test]
    NCV.mkdir(exist_ok=True)
    if act=='fit':
        for j in range(4): run_new(j,rows,split([r['speaker'] for r in rows]))
    elif act=='oldtest':predict_test(CV,rows,range(4),False)
    elif act=='newtest':predict_test(NCV,rows,range(4))
    else:
        folder=CV if act=='old' else NCV
        pred={str(j):collect(rows,folder,j) for j in range(4)}
        pred['combo']=np.mean(list(pred.values()),axis=0)
        report(rows,pred,'oof')

