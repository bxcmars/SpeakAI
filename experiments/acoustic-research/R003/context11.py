"""Lightweight supervised adapters over fixed hidden layers. Speech features only."""
import torch
from torch import nn
import torch.nn.functional as F
def within_phone(severity,tar,votes,mask,speaker):
    # Compare the same target sound across different speakers. Never use unknown votes.
    score=severity.float().flatten()
    ph=tar.long().flatten()
    label=votes.flatten(0,1)
    known=mask.flatten()&(label.sum(1)>.95)
    bad=known&(label[:,0]>=.59)
    good=known&(label[:,2]>=.79)
    who=(speaker[:,None].long()*43+tar.long()).flatten()
    def aggregate(values):
        x=score.new_zeros(43).scatter_add_(0,ph,values)
        y=score.new_zeros(125*43).scatter_add_(0,who,values)
        return x[ph]-y[who]
    def contrast(left,right,sign):
        ct=aggregate(right.float())
        ref=aggregate(score*right)/ct.clamp_min(1.)
        w=(ct>.5)&left
        return (w*F.softplus(1+sign*(ref-score))).sum(),w.sum()
    a,n=contrast(bad,good,1.)
    b,m=contrast(good,bad,-1.)
    return (a+b)/(n+m).clamp_min(1)
def group_gap(pred,human,speaker):
    # Pairwise residual error keeps genuine changes in the target rather than suppressing them.
    e=pred-human
    diff=e[:,None]-e[None,:]
    m=(speaker[:,None]==speaker[None,:])&~torch.eye(len(pred),device=e.device,dtype=torch.bool)
    q=.55+.45*torch.exp(-((human[:,None]-human[None,:])/.36).square())
    w=q*m
    return (w*(diff.square()+.05**2).sqrt()).sum()/w.sum().clamp_min(1)-.05*(m.any().float())
def leave_self_out(y,speaker,train):
    # Use only training speakers. Shut off every held-out label before computing a mean.
    result=torch.full_like(y,float("nan"))
    subset=y[train]
    _,where,count=torch.unique(speaker[train],return_inverse=True,return_counts=True)
    if count.min()<2:raise ValueError('Need multiple recordings from each training speaker')
    sums=y.new_zeros((len(count),y.shape[1])).index_add_(0,where,subset)
    result[train]=(sums[where]-subset)/(count[where,None]-1)
    return result
class ContextHead(nn.Module):
    def __init__(self,hidden=112,drop=.18,center=.32,branch=True,attention=False):
        super().__init__()
        self.center=center
        self.branch=branch
        self.attention=attention
        for name,width in [('phone',57),('word',173),('sent',85)]:
            self.register_buffer(name+'_mean',torch.zeros(width))
            self.register_buffer(name+'_sig',torch.ones(width))
        self.mix=nn.Parameter(torch.zeros(5))
        self.hmix=nn.Parameter(torch.zeros(2))
        def adapter(ch,d):
            return nn.Sequential(nn.LayerNorm(ch,elementwise_affine=False),nn.Dropout(drop),nn.Linear(ch,d),nn.GELU())
        self.wav=adapter(1024,64);self.hub=adapter(768,48);self.zip=adapter(1407,48)
        self.phone_code=nn.Embedding(43,32)
        self.sound=nn.Sequential(nn.Linear(160,64),nn.LayerNorm(64))
        self.prototype=nn.Parameter(torch.randn(43,64)*.13)
        self.fuse=nn.Sequential(nn.Linear(160+57+32+64+2,hidden),nn.LayerNorm(hidden),nn.GELU())
        self.pre=nn.Conv1d(hidden,hidden,3,padding=1)
        self.post=nn.Conv1d(hidden,hidden,3,padding=1)
        self.norm=nn.LayerNorm(hidden)
        self.act=nn.Sequential(nn.GELU(),nn.Dropout(drop))
        self.att=nn.MultiheadAttention(hidden,4,dropout=drop,batch_first=True) if attention else None
        self.ph=nn.Sequential(nn.Linear(hidden,64),nn.GELU(),nn.Dropout(drop),nn.Linear(64,3))
        self.local=nn.Sequential(nn.Linear(173,48),nn.LayerNorm(48),nn.GELU(),nn.Dropout(drop))
        self.word_net=nn.Sequential(nn.Linear(hidden+48+3+3+2,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(drop),nn.Linear(96,6))
        self.pool=nn.Linear(hidden,2)
        self.summary=nn.Sequential(nn.Linear(85,48),nn.GELU(),nn.Dropout(drop))
        self.reference_level=nn.Sequential(nn.Linear(4*hidden+48+6+3,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(drop),nn.Linear(128,4))
        # Residual evidence: weak words / phones and fluency. No raw speaker embedding.
        self.difference=nn.Sequential(nn.Linear(48+18+3+2+6+3,80),nn.GELU(),nn.Dropout(drop),nn.Linear(80,4))
        self.condition=nn.Sequential(nn.Linear(4*hidden+48+6*3+3+2,96),nn.GELU(),nn.Dropout(drop),nn.Linear(96,4))
    def forward(self,tar,wi,num,ctx,x,mask,zip_features,margins):
        seq=mask[:,:,None]
        def aggregate(h,p,adapter):
            a=(h*p.softmax(0).to(h.dtype)[None,None,:,None]).sum(2).float()
            return adapter(a)
        def standard(x,m,s):return ((x.float()-m)/s).clamp(-5.,5.)
        a=aggregate(ctx[:,:,:5],self.mix,self.wav)
        b=aggregate(ctx[:,:,5:,:768],self.hmix,self.hub)
        c=self.zip(zip_features.float())
        style=torch.cat([a,b,c],-1).float()
        h=style-self.center*(style*seq).sum(1,keepdim=True)/seq.sum(1,keepdim=True).clamp_min(1.)
        emb=F.normalize(self.sound(h).float(),dim=-1,eps=1.e-5)
        prototypes=F.normalize(self.prototype.float(),dim=-1)
        cls=(emb@prototypes.T).float()*12
        target=cls.gather(-1,tar[:,:,None])
        competitor=cls.masked_fill(torch.arange(43,device=tar.device)==tar[:,:,None],-1.e3).amax(-1,keepdim=True)
        norms=standard(num,self.phone_mean,self.phone_sig)
        z=self.fuse(torch.cat([h,norms,self.phone_code(tar),emb*prototypes[tar]*32,
            target/4,(target-competitor)/4],-1))*seq
        y=self.pre(z.transpose(1,2))*mask[:,None,:]
        z=self.norm(z+self.post(self.act(y)).transpose(1,2)*seq)*seq
        if self.att is not None:z=z+self.att(z,z,z,key_padding_mask=~mask,need_weights=False)[0]*seq
        ph=self.ph(z).float()
        risk=ph[:,:,0]-torch.logsumexp(ph[:,:,1:],-1)
        prob=ph.softmax(-1)
        weights=self.pool(z).float().masked_fill(~seq,-1.e4).softmax(1)
        m=(wi[:,:,None]==torch.arange(20,device=wi.device)[None,None,:])&seq
        count=m.float().sum(1)
        valid=(count>0)[:,:,None]
        with torch.autocast(device_type=tar.device.type,enabled=False):
            mean=torch.bmm(weights.transpose(1,2),z.float())
            std=(torch.bmm(weights.transpose(1,2),z.float().square())-mean.square()).clamp_min(1.e-5).sqrt()
            pooled=torch.bmm(m.transpose(1,2).float(),torch.cat([z.float(),prob,target/4,(target-competitor)/4],-1))/count.clamp_min(1)[:,:,None]
            maxprob=(prob[:,:,None,:]*m[:,:,:,None]).amax(1)
        local=standard(margins,self.word_mean,self.word_sig)
        local=torch.cat([local[:,:,:4],torch.zeros_like(local[:,:,4:5]),local[:,:,5:]],2)
        local=self.local(local) if self.branch else local[:,:,:48]*0
        word=self.word_net(torch.cat([pooled,maxprob,local],-1)).float()
        ords=word[:,:,1:]
        stats=torch.cat([-word[:,:,:1],ords.sigmoid()],-1)
        avg=(stats*valid).sum(1)/valid.sum(1).clamp_min(1.)
        top=stats.masked_fill(~valid,-100.).topk(2,dim=1).values.clip(-6,6)
        hard=stats[:,:,2]*valid[:,:,0]
        extra=torch.stack([hard.sum(1).clamp_max(5)/2,top[:,0,2]*top[:,1,2]],-1)
        ph_avg=(prob*seq).sum(1)/seq.sum(1).clamp_min(1.)
        u=standard(x,self.sent_mean,self.sent_sig)
        u=torch.cat([u[:,:10],torch.zeros_like(u[:,10:11]),u[:,11:]],1)
        speech=self.summary(u)
        level=self.reference_level(torch.cat([mean.flatten(1),std.flatten(1),speech,avg,ph_avg],1)).float()
        variance=(((stats-avg[:,None,:]).square()*valid).sum(1)/valid.sum(1).clamp_min(1.)).clamp_min(1.e-6).sqrt()
        ph_var=(((prob-ph_avg[:,None,:]).square()*seq).sum(1)/seq.sum(1).clamp_min(1.)).clamp_min(1.e-6).sqrt()
        delta=self.difference(torch.cat([speech,avg,top.flatten(1),ph_avg,extra,variance,ph_var],1)).float()
        aux=self.condition(torch.cat([mean.flatten(1),std.flatten(1),speech,avg,top.flatten(1),ph_avg,extra],1)).float()
        out=torch.cat([level+delta,aux[:,:1]],1)
        return out,word[:,:,0],ph,ords,aux[:,1:],risk,cls,level,delta

