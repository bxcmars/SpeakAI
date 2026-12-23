"""Independent projections for base SSL and phone encoder. Three supervision levels."""
import torch
from torch import nn
from unitnet import word_map
class Grain(nn.Module):
    def __init__(self,zip_dim=0,drop=.20,hidden=96,context='att',base_width=768,base_layers=4):
        super().__init__()
        self.register_buffer('mean',torch.zeros(85))
        self.register_buffer('scale',torch.ones(85))
        self.register_buffer('umean',torch.zeros(57))
        self.register_buffer('uscale',torch.ones(57))
        self.depth=base_layers
        self.base_mix=nn.Parameter(torch.zeros(base_layers))
        self.hub_mix=nn.Parameter(torch.zeros(2))
        self.base=nn.Sequential(nn.LayerNorm(base_width,elementwise_affine=False),nn.Dropout(drop),nn.Linear(base_width,48),nn.GELU())
        self.hub=nn.Sequential(nn.LayerNorm(768,elementwise_affine=False),nn.Dropout(drop),nn.Linear(768,48),nn.GELU())
        self.zenc=nn.Sequential(nn.LayerNorm(zip_dim,elementwise_affine=False),nn.Dropout(drop),nn.Linear(zip_dim,48),nn.GELU()) if zip_dim else None
        self.embed=nn.Embedding(43,32)
        self.merge=nn.Sequential(nn.Linear(57+32+96+(48 if zip_dim else 0),hidden),nn.LayerNorm(hidden),nn.GELU())
        self.conv1=nn.Conv1d(hidden,hidden,3,padding=1)
        self.conv2=nn.Conv1d(hidden,hidden,3,padding=1)
        self.act=nn.Sequential(nn.GELU(),nn.Dropout(drop))
        self.norm=nn.LayerNorm(hidden)
        self.att=nn.MultiheadAttention(hidden,4,dropout=drop,batch_first=True) if context=='att' else None
        self.headphone=nn.Sequential(nn.Linear(hidden,48),nn.GELU(),nn.Dropout(drop),nn.Linear(48,3))
        self.headword=nn.Sequential(nn.Linear(hidden+3,64),nn.GELU(),nn.Dropout(drop),nn.Linear(64,5))
        self.pool=nn.Linear(hidden,2)
        self.extra=nn.Sequential(nn.Linear(85,40),nn.GELU(),nn.Dropout(drop))
        self.head=nn.Sequential(nn.Linear(4*hidden+40+10+3,128),nn.GELU(),nn.Dropout(drop),nn.Linear(128,5))
    def forward(self,tar,wi,num,ctx,x,mask,zip_features=None):
        def mix(a,p):
            return (a*p.softmax(0).to(a.dtype)[None,None,:,None]).sum(2).float()
        m=mask[:,:,None]
        h=[self.base(mix(ctx[:,:,:self.depth,:],self.base_mix)),self.hub(mix(ctx[:,:,self.depth:,:768],self.hub_mix))]
        h.extend([self.embed(tar),((num-self.umean)/self.uscale).clamp(-5,5)])
        if self.zenc is not None:h.append(self.zenc(zip_features.float()))
        z=self.merge(torch.cat(h,-1))*m
        u=self.conv1(z.transpose(1,2))*mask[:,None,:]
        z=self.norm(z+self.conv2(self.act(u)).transpose(1,2)*m)*m
        if self.att is not None:z=z+self.att(z,z,z,key_padding_mask=~mask,need_weights=False)[0]*m
        ph=self.headphone(z).float()
        prob=ph.softmax(-1)
        a=self.pool(z).float().masked_fill(~m,-1e4).softmax(1)
        wm=word_map(wi,mask)
        den=wm.sum(1)
        with torch.autocast(device_type=x.device.type,enabled=False):
            mean=torch.bmm(a.transpose(1,2),z.float())
            var=torch.bmm(a.transpose(1,2),z.float().square())-mean.square()
            std=var.clamp_min(1e-5).sqrt()
            wav=torch.bmm(wm.transpose(1,2),torch.cat([z.float(),prob],-1))/den.clamp_min(1)[:,:,None]
        wp=self.headword(wav).float()
        valid=(den>0)[:,:,None]
        stats=torch.cat([-wp[:,:,:1],torch.sigmoid(wp[:,:,1:])],-1)
        agg=(stats*valid).sum(1)/valid.sum(1)
        extreme=stats.masked_fill(~valid,-100.).amax(1)
        phone_avg=(prob*m).sum(1)/m.sum(1)
        # Never use the decoded-string edit rate to predict human pronunciation.
        t=((x-self.mean)/self.scale).clamp(-5,5)
        t=torch.cat([t[:,:10],torch.zeros_like(t[:,10:11]),t[:,11:]],1)
        sent=self.head(torch.cat([mean.flatten(1),std.flatten(1),agg,extreme,phone_avg,self.extra(t)],1))
        return sent.float(),wp[:,:,0],ph,wp[:,:,1:]
