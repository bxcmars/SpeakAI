"""Only expert phonetic labels are used from EpaDB, with a corpus-specific nuisance intercept."""
from evidence9 import torch,F,within_phone
def sounds(risk,identity,labels,target,mask,sp,bias):
    known=(labels>=0)&mask
    positive=(labels==0)&known
    negative=(labels>0)&known
    weight=known.float()*(1.+(labels==2)*1.5)
    bce=F.binary_cross_entropy_with_logits(.82*risk+bias[target],negative.float(),reduction='none')
    loss=(bce*weight).sum()/weight.sum().clamp_min(1.)
    cls=F.cross_entropy(identity.transpose(1,2),target,reduction='none')
    correct=(cls*positive).sum()/positive.sum().clamp_min(1.)
    votes=torch.stack([negative,torch.zeros_like(positive),positive],-1).float()
    contrast=within_phone(risk,target,votes,mask,sp)
    return loss+.26*contrast+.15*correct
def auxiliary():
    from data9 import load,BASE,np,json,sha,t
    p=BASE/'epa.npz'
    info=json.loads((BASE/'epa13_inventory.json').read_text('utf8'))
    assert sha(p)==info['sha']
    extra=load('epa')
    with np.load(p) as z:
        assert np.array_equal(z['ids'],extra['ids']) and len(set(z['speaker']))<=19
        assert not any(k in z for k in ('grade','rating','raters','y','score'))
        extra['annot']=t(z['labels'])
        extra['who']=t(np.unique(z['speaker'],return_inverse=True)[1].reshape(-1).astype('int64'))
    return extra
