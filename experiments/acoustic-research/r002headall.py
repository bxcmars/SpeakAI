from r002 import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
z=np.load(out/'r002wavall.npz')
vec=dict(zip(z['ids'],z['vec']))
def pack(rows):
    x,y,s=prepare(rows,{k:[] for k in vec})
    f=np.stack([vec[q['id']] for q in rows if q['id'] in vec])
    return x,y,s,f
x,y,s,f=pack(sets[0])
b=model(x,y,s)
candidates=[]
for layer in range(3):
    scaler=StandardScaler().fit(f[:,layer])
    train=scaler.transform(f[:,layer])
    for alpha in [100,1000,10000]:
        head=Ridge(alpha=alpha).fit(train,y)
        residual=Ridge(alpha=alpha).fit(train,y-b.predict(x))
        def check(dataset):
            u,t,g,vv=dataset
            a=scaler.transform(vv[:,layer])
            return [metrics(i.clip(0,100),t,g) for i in (head.predict(a),b.predict(u)+residual.predict(a))]
        candidates.append((layer,alpha,check(pack(sets[1])),check(pack(sets[2]))))
for j in (0,1):
    k=min(candidates,key=lambda z:z[2][j][0])
    print('selected',j,[6,12,24][k[0]],k[1],k[2][j],k[3][j])
