"""Training losses on human supervision only. No extra inference inputs."""
import torch
def adverse(prediction,target):
    # Recordings below 40 are rare. Penalize optimistic errors over 3 points,
    # while counteracting unwarranted downgrades on nearby midrange examples.
    e=(prediction-target)/20.
    high=(e-.15).clamp_min(0.)
    low=(-e-.25).clamp_min(0.)
    return (target<40)*(high+.35*high.square())+.4*((target>=40)&(target<60))*(low+.2*low.square())
def lexical_gap(p,y,words,mask,sp):
    # Batch sizes are small, so explicitly enumerate all pairs.
    # Reject same-utterance matches and padding even when word IDs coincide.
    same=(sp[:,None]==sp[None,:])&~torch.eye(len(sp),device=sp.device,dtype=torch.bool)
    match=(words[:,:,None,None]==words[None,None,:,:])&mask[:,:,None,None]&mask[None,None,:,:]&same[:,None,:,None]
    err=p-y
    diff=err[:,:,None,None]-err[None,None,:,:]
    target=(y[:,:,None,None]-y[None,None,:,:]).abs()
    importance=.65+.9*(target>1.49)+.5*(target<=.21)
    w=match*importance
    return (((diff.square()+.05**2).sqrt()-.05)*w).sum()/w.sum().clamp_min(1.)
def tied_targets(p,y,sp):
    same=(sp[:,None]==sp[None,:])&~torch.eye(len(sp),device=sp.device,dtype=torch.bool)
    err=p-y
    diff=err[:,None]-err[None,:]
    target=(y[:,None]-y[None,:]).abs()
    # Emphasize well-matched pairs and clear changes, downweight ambiguous pairs.
    importance=.35+.95*torch.exp(-(target/.15).square())+.65*(target>=.5)
    weight=same*importance
    return ((((diff.square()+.04**2).sqrt()-.04)+.24*diff.square())*weight).sum()/weight.sum().clamp_min(1.)
def word_keys(d):
    from corpus import load_rows
    import numpy as np
    rows=[r for r in load_rows() if r['split']=='train']
    assert np.array_equal(d['ids'],[r['id'] for r in rows])
    items=[r['reference'].split() for r in rows]
    assert np.array_equal(list(map(len,items)),d['nw'])
    return torch.as_tensor(np.unique([w for row in items for w in row],return_inverse=True)[1].reshape(-1).astype('int64'),device=d['tar'].device)
