"""Small local multi-task network on frozen WavLM representations, trained only on human labels."""
from frames import *
import torch
from torch import nn
import torch.nn.functional as F
def reduce_frames(x,s=3):
    n=x.shape[0]//s
    if n==0:raise ValueError('too short')
    return x[:n*s].reshape(n,s,*x.shape[1:]).mean(axis=1,dtype=np.float32).astype('float16')
def energy(signal,text):
    xx=signal[:len(signal)//320*320].reshape(-1,320)
    db=10*np.log10(1e-10+np.mean(xx**2,axis=1))
    active=np.where(db>=np.percentile(db,95)-25)[0]
    l,r=active[0],active[-1]+1
    gaps=np.diff(active)-1
    count=max(len(text.split()),1)
    return np.array([count,len(signal)/16000,(r-l)*.02/count,len(active)/(r-l),gaps.max(initial=0)*.02,
            gaps[gaps>=10].sum()/(r-l),np.std(db[active]),np.mean(abs(np.diff(db)))],dtype='float32')
class TemporalHead(nn.Module):
    def __init__(self,dim=768,cov=8,hidden=72,mode='conv',drop=.25):
        super().__init__()
        self.mode=mode
        self.mix=nn.Parameter(torch.zeros(4))
        self.project=nn.Sequential(nn.LayerNorm(dim,elementwise_affine=False),nn.Dropout(drop),nn.Linear(dim,hidden),nn.GELU())
        if mode=='conv':
            self.tcn=nn.Sequential(nn.Conv1d(hidden,hidden,5,padding=2),nn.GELU(),nn.Dropout(drop),nn.Conv1d(hidden,hidden,3,padding=1))
        elif mode=='gru':
            self.recurrent=nn.GRU(hidden,hidden//2,batch_first=True,bidirectional=True)
        self.att=nn.Sequential(nn.Linear(hidden,32),nn.Tanh(),nn.Linear(32,2))
        self.reg=nn.Sequential(nn.LayerNorm(hidden*4),nn.Dropout(drop),nn.Linear(hidden*4,64),nn.GELU())
        self.extra=nn.Sequential(nn.Linear(cov,32),nn.GELU(),nn.Dropout(.1))
        self.head=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Dropout(.15),nn.Linear(48,5))
    def forward(self,x,mask,cov):
        # no speaker identity, demographic or rater metadata as input
        x=(x*self.mix.softmax(0).to(x.dtype)[None,None,:,None]).sum(2)
        z=self.project(x.float())*mask[:,:,None]
        if self.mode=='conv':
            z=z+self.tcn(z.transpose(1,2)).transpose(1,2)
        elif self.mode=='gru':
            packed=nn.utils.rnn.pack_padded_sequence(z.float(),mask.sum(1).cpu(),batch_first=True,enforce_sorted=False)
            y,_=self.recurrent(packed)
            z=z+nn.utils.rnn.pad_packed_sequence(y,batch_first=True,total_length=z.size(1))[0]
        w=self.att(z).float().masked_fill(~mask[:,:,None],-1e4).softmax(1)
        with torch.autocast(device_type=x.device.type,enabled=False):
            mean=torch.bmm(w.transpose(1,2),z.float())
            std=(torch.bmm(w.transpose(1,2),z.float().square())-mean.square()).clamp_min(1e-5).sqrt()
        h=self.reg(torch.cat([mean,std],dim=2).flatten(1))
        return self.head(torch.cat([h,self.extra(cov)],1)).float()

