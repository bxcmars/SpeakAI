from verify_wave import *
from stack import combine,zipseg,word_data,read,apply,words
import stack
from corpus import load_rows
def check():
    m=Scorer('cuda')
    tt=[r for r in load_rows() if r['part']=='test']
    pred=np.load(OUT/'selected.npz')
    keys=['030120029','001140100','000440005','001140108','014040081','096100015','096080014','020300171']
    for k in keys:
        i=next(t for t,r in enumerate(tt) if r['id']==k)
        r=tt[i]
        cache=np.load(OUT/'neutral'/(k+'.npz'))
        waveform=read(DATA/r['wav']);text=' '.join(words(r['reference']))
        q,h=m.hub(waveform)
        v,info=combine(waveform,text,m.base(waveform),q,h)
        zx=zipseg({'p'+str(j):t for j,t in enumerate(m.zip(waveform))},v['ix'])
        czip=zipseg(np.load(OUT/'zip'/(k+'.npz')),cache['ix'])
        wd=word_data(q,text)
        p=m.estimate(v,zx,wd)
        cached=m.estimate(cache,czip,word_data(cache['logits'],r['reference']))
        print(k,round(float(pred['p'][i]),3),round(cached,3),round(p,3),'coverage',round(float(pred['completion'][i]),3),round(float(apply(m.completion,wd,np.array([len(wd)]))[0]),3),'deltas',[(nm,round(float(abs(cache[nm]-v[nm]).max()),4)) for nm in ['h','ix','num','cov']],'z',round(float(abs(zx-czip).max()),4),flush=True)
if __name__=='__main__':check()
