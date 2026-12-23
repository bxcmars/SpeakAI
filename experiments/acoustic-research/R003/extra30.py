"""Train-only word labels. The insertion evidence uses audio, phone reference and boundaries."""
from evidence9 import PairHead,nn,torch,F
import numpy as np
def targets():
    from corpus import load_rows,OUT
    rows=[r for r in load_rows() if r['split']=='train']
    a=np.load(OUT/'targets_train.npz')
    assert np.array_equal(a['ids'],[r['id'] for r in rows])
    w=[v for r in rows for v in r['raw']['words']]
    assert np.array_equal(a['wf'],[v['accuracy'] for v in w])
    y=np.zeros((len(w),5,6),'float32')
    for j,item in enumerate(w):
        for k,(t,v) in enumerate(zip(item['phones'],item['accuracy'])):
            positions=[i for i,p in enumerate(t.split()) if p.startswith('[')]
            if not positions:continue
            n=len(t.split())
            y[j,k]=[True,0 in positions,any(0<i<n-1 for i in positions),n-1 in positions,v>=4,v<4]
    return y.mean(1)
def extend(d,control=False):
    from data9 import BASE,OUT,sha
    assert d['margins'].shape[1]==173
    with np.load(BASE/('insert30_'+d['src']+'.npz')) as z:
        assert np.array_equal(d['ids'],z['ids']) and np.array_equal(d['nw'],z['nw'])
        assert z['source']==sha(OUT/'insert30.py') and z['base']==sha(BASE/(d['src']+'.npz'))
        u=torch.from_numpy(z['word']).to(d['margins'].device)
    if control:u.zero_()
    return dict(d,margins=torch.cat((d['margins'],u),1))
class ExtraHead(PairHead):
    def import_original(self,weights):
        self.load_state_dict(weights)
        self.add_branch()
    def add_branch(self):
        self.register_buffer('extra_mean',torch.zeros(153))
        self.register_buffer('extra_sig',torch.ones(153))
        self.special=nn.Sequential(nn.Linear(153,64),nn.LayerNorm(64),nn.GELU())
        self.merge=nn.Linear(64,48,bias=False)
        nn.init.zeros_(self.merge.weight)
        self.events=nn.Sequential(nn.Linear(self.word_net[0].in_features+64,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,6))
        nn.init.constant_(self.events[-1].bias,-2.8)
        return self
    def center_new(self,d,train):
        ok=np.zeros(len(d['nw']),bool);ok[train]=True
        x=d['margins'][np.repeat(ok,d['nw']),173:].float()
        assert len(x)>1 and torch.isfinite(x).all()
        self.extra_mean.copy_(x.mean(0))
        self.extra_sig.copy_(x.std(0).clamp_min(.0001))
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
        local=standard(margins[:,:,:173],self.word_mean,self.word_sig)
        local=torch.cat([local[:,:,:4],torch.zeros_like(local[:,:,4:5]),local[:,:,5:]],2)
        local=self.local(local) if self.branch else local[:,:,:48]*0
        added=self.special(standard(margins[:,:,173:],self.extra_mean,self.extra_sig))
        updated=local+self.merge(added)
        word=self.word_net(torch.cat([pooled,maxprob,updated],-1)).float()
        events=self.events(torch.cat([pooled,maxprob,local,added],-1)).float()
        ords=word[:,:,1:]
        stats=torch.cat([-word[:,:,:1],ords.sigmoid()],-1)
        avg=(stats*valid).sum(1)/valid.sum(1).clamp_min(1.)
        top=stats.masked_fill(~valid,-100.).topk(2,dim=1).values.clip(-6,6)
        hard=stats[:,:,2]*valid[:,:,0]
        extra=torch.stack([hard.sum(1).clamp_max(5)/2,top[:,0,2]*top[:,1,2]],-1)
        ph_avg=(prob*seq).sum(1)/seq.sum(1).clamp_min(1.)
        u=standard(x,self.sent_mean,self.sent_sig)
        u=torch.cat([u[:,:10],torch.zeros_like(u[:,10:11]),u[:,11:]],1)
        out=self.sent_net(torch.cat([mean.flatten(1),std.flatten(1),self.summary(u),avg,top.flatten(1),ph_avg,extra],1)).float()
        return out[:,:5],word[:,:,0],ph,ords,out[:,5:],risk,cls,events
