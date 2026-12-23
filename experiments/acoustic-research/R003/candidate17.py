"""Core of R003.9 short-prompt inference. Compiled into the isolated candidate by build17.py."""
def load_heads(self):
    self.large=Alternative('large',self.device)
    self.zip=Zipa()
    self.bert=None
    self.heads=[]
    for name in self.config['params']:
        for k in range(5):
            state=torch.load(A/f'heads/{name}_{k}.pt',map_location='cpu',weights_only=True)
            if state['fold']!=k:raise ValueError('Incorrect speaker fold')
            model=PairHead(**state['config'])
            model.load_state_dict(state['weights'])
            self.heads.append((name,model.eval().to(self.device)))
@torch.inference_mode()
def project(self,z,zipx,word,alt):
    def t(x):return torch.as_tensor(x,device=self.device).unsqueeze(0)
    ctx=alternate_context(z['h'],alt)
    nw=len(word)
    if not 3<=nw<=10:raise ValueError('short references only')
    margins=np.zeros((20,173),dtype='float32')
    margins[:nw]=z['margins']
    margins[:,4]=0.
    cov=z['cov'].astype('float32').copy();cov[10]=0.
    data=[t(z['tar']).long(),t(z['wi']),t(z['num']),t(ctx),t(cov),torch.ones((1,len(ctx)),device=self.device,dtype=torch.bool),
          t(zipx.astype('float16')),t(margins)]
    with torch.autocast('cuda',dtype=torch.float16,enabled=self.device=='cuda'):
        scores=[net(*data)[:5] for _,net in self.heads]
    a,w,p,o,u=[torch.stack(x).squeeze(1) for x in zip(*scores)]
    grades=(a.cpu().numpy()*YS+Y0).clip(0,100).mean(0,dtype=float)
    words_raw=(w[:,:nw].cpu().numpy()*20+80).clip(0,100).mean(0,dtype=float)
    ordinal=o[:,:nw].sigmoid().cpu().numpy().mean(0,dtype=float)
    phones=p.softmax(-1).cpu().numpy().mean(0,dtype=float)
    aux=u.sigmoid().cpu().numpy().mean(0,dtype=float)
    x=word.copy();x[:,4]=0.
    coverage=predict(self.completion,x,np.array([nw]))[0]
    return grades,words_raw,ordinal,phones,coverage,aux
def estimate(self,z,zipx,word,alt):
    values=self.project(z,zipx,word,alt)
    if not all(np.isfinite(x).all() for x in values):
        return float('nan'),np.zeros(len(word)),float('nan')
    grade,w,ordinal,ph,c,aux=values
    data=dict(pred=grade[None,:],word=w[None,:],ordinal=ordinal[None,:,:],phones=ph[None,:,:],nw=[len(w)],aux=aux[None,:])
    score=grade9(data,np.asarray([c]),self.config['calibration'])[0]
    corrected=adjust(score,float(c),float(z['voice_cap']))
    return float(corrected),ordinal[:,2],float(c)
