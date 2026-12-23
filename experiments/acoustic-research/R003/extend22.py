"""Expand the phone inputs while preserving the existing network at initialization."""
from evidence9 import PairHead,nn,torch
import numpy as np
class EvidenceHead(PairHead):
    def __init__(self,**cfg):
        super().__init__(**cfg)
        old=self.fuse[0]
        self.fuse[0]=nn.Linear(old.in_features+51,old.out_features)
        self.phone_mean=torch.zeros(108)
        self.phone_sig=torch.ones(108)
    def import_original(self,weights):
        p=weights['fuse.0.weight']
        assert weights['phone_mean'].shape==(57,)
        m=160+57
        self.load_state_dict(dict(weights,**{'fuse.0.weight':torch.cat((p[:,:m],p.new_zeros((len(p),51)),p[:,m:]),1),
            'phone_mean':torch.cat((weights['phone_mean'],torch.zeros(51))),'phone_sig':torch.cat((weights['phone_sig'],torch.ones(51)))}))
    def center_new(self,d,train):
        ok=np.zeros(len(d['n']),bool);ok[train]=True
        x=d['num'][np.repeat(ok,d['n']),57:].float()
        assert len(x)>1 and torch.isfinite(x).all()
        self.phone_mean[57:].copy_(x.mean(0))
        self.phone_sig[57:].copy_(x.std(0).clamp_min(.0001))
def extend(d,control=False):
    from data9 import BASE,OUT,sha
    assert d['num'].shape[1]==57
    if control:extra=d['num'].new_zeros((len(d['num']),51))
    else:
        with np.load(BASE/('evidence22_'+d['src']+'.npz')) as z:
            assert np.array_equal(d['ids'],z['ids']) and np.array_equal(d['n'],z['n'])
            assert np.array_equal(d['tar'].cpu().numpy(),z['tar']) and np.array_equal(d['wi'].cpu().numpy(),z['wi'])
            assert z['source']==sha(OUT/'gop22.py')
            extra=torch.from_numpy(z['x']).to(d['num'].device)
    return dict(d,num=torch.cat((d['num'],extra),1))
