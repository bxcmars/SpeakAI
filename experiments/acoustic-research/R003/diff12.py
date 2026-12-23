"""Do not give the model IDs. Build train-only matched batches and measure true differences."""
import numpy as np,torch
def paired_batches(train,sp,y,rng,epoch):
    arrays=[]
    for key in np.unique(sp[train]):
        u=train[sp[train]==key]
        assert len(u)==20
        if epoch%2:order=rng.permutation(u)
        else:order=u[np.argsort(y[u]+rng.normal(size=len(u))*.07)]
        arrays.append(order.reshape(5,4))
    blocks=np.concatenate(arrays)
    rng.shuffle(blocks)
    return np.split(blocks.reshape(-1),len(blocks)//10)
def difference(p,y,sp):
    same=(sp[:,None]==sp[None,:])&~torch.eye(len(sp),device=sp.device,dtype=torch.bool)
    actual=y[:,None]-y[None,:]
    predicted=p[:,None]-p[None,:]
    stable=same&(actual.abs()<=.100001)
    large=same&(actual.abs()>=.499999)
    def avg(x,m):return (x*m).sum()/m.sum().clamp_min(1)
    diff=predicted-actual
    delta=avg((diff.square()+.07**2).sqrt()-.07,same)
    risk=avg((diff.abs()-.12).clamp(0,1.75).square(),stable)
    change=avg((.5*actual.abs().clamp_max(1.)-actual.sign()*predicted).clamp_min(0),large)
    return .55*delta+3.8*risk+.75*change
