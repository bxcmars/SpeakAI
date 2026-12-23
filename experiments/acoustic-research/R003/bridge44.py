"""Independent, label-free inference layer. The only inputs are local acoustic evidence and explicit scope and time."""
import numpy as np
from scope41 import ensure
from capture43 import token
def source_key(g,samples):
    txt,lo,hi=token(g)
    # At 16 kHz 4-decimal seconds can describe one sample after the true end.
    ensure(0<=lo<min(hi,samples) and hi<=samples+1,'fragment_bounds')
    return txt,lo,min(hi,samples)
def clip_key(text,offset,samples):
    lo=round(offset*16000)
    return text,lo,lo+samples
def physical(accuracy,completion,fluency,prosody):
    return .008*accuracy*completion+.1*(fluency+prosody)
def valid(arr,size,limit):
    a=np.asarray(arr,float)
    ensure(a.shape==size and np.isfinite(a).all() and (a>=0).all() and (a<=limit).all(),'out_of_range')
    return a
def inputs(q):
    n=len(q['word']);m=len(q['wi'])
    ensure(3<=n<=10 and n<=m,'fragment_size')
    w=valid(q['word'],(n,),100.)
    g=valid(q['pred'],(5,),100.)
    o=valid(q['ordinal'],(n,5),1.)
    p=valid(q['phones'],(m,3),1.)
    wi=np.asarray(q['wi'])
    ensure(np.issubdtype(wi.dtype,np.integer) and np.all(np.diff(wi)>=0) and np.array_equal(np.unique(wi),np.arange(n)),'phone_index')
    ensure(np.max(abs(p.sum(1)-1))<.002,'invalid_phone_distribution')
    c,cap,short=valid([q['completion'],q['cap'],q['short']],(3,),100.)
    return w,g,o,p,wi,c,cap,short
def apply(x,v):
    coeff=np.asarray(v,float)
    ensure(coeff.shape==(x.shape[1]+1,) and np.isfinite(coeff).all() and (coeff[1:]>=0).all(),'invalid_transfer_weights')
    return (coeff[0]+x@coeff[1:]).clip(0,100)
def phone_matrix(ph):
    return np.column_stack((ph[:,1]+ph[:,2],ph[:,2]))
def word_matrix(w,o,ph,counts):
    k=counts.cumsum()-counts
    return np.c_[w,100*(1-o),np.add.reduceat(ph,k)/counts,np.minimum.reduceat(ph,k)]
def accuracy_matrix(g,short,c,word,ph,nw,n):
    k=nw.cumsum()-nw
    # Recover what the historical local total implies about accuracy, before any activity cap.
    implied=((short-.1*(g[:,2]+g[:,3]))/(.008*np.maximum(1,c))).clip(0,100)
    return np.c_[g[:,1],implied,np.add.reduceat(word,k)/nw,
       100-np.sqrt(np.add.reduceat((100-word)**2,k)/nw),np.add.reduceat(ph,n.cumsum()-n)/n]
def bridge(q,cfg):
    w,g,o,ph,wi,c,cap,short=inputs(q)
    counts=np.bincount(wi);n=len(w)
    phone=apply(phone_matrix(ph),cfg['phone'])
    word=apply(word_matrix(w,o,phone,counts),cfg['word'])
    h=min(1.,cap/max(c,1.e-6))
    unguarded=min(100.,short/h) if h else 0.
    acc=apply(accuracy_matrix(g[None,:],np.array([unguarded]),np.array([c]),word,phone,np.array([n]),np.array([len(ph)])),cfg['accuracy'])
    return dict(words=n,accuracy=float(acc[0]),completion=min(c,cap),fluency=float(g[2]*h),prosody=float(g[3]*h),
          word_acoustic=word.tolist(),phone_count=len(ph))
def aggregate(parts,missing,unknown,flow):
    ensure(parts and missing>=0 and unknown>=0 and 0<flow<=1,'empty_or_invalid_evidence')
    mass=sum(v['words']*v['completion'] for v in parts)
    known=missing+sum(v['words'] for v in parts)
    ensure(mass>0 and 0<known,'no_measured_speech')
    def weighted(k):return sum(v['words']*v['completion']*v[k] for v in parts)/mass
    a,f,p=map(weighted,('accuracy','fluency','prosody'))
    c=mass/known
    value=physical(a,c,f*flow,p)
    # Only hypothetical extremes for unresolved words. No probabilistic interpretation.
    more=100*unknown
    low=physical(a,mass/(known+unknown),f*flow,p)
    high=physical((a*mass+100*more)/(mass+more),(mass+more)/(known+unknown),
                  ((f*mass+100*more)/(mass+more))*flow,(p*mass+100*more)/(mass+more))
    ensure(0<=low<=value+1.e-8 and value<=high+1.e-8 and high<=100.000001,'invalid_scenarios')
    return {k:round(float(v),5) for k,v in dict(estimate=value,accuracy=a,completion=c,fluency=f*flow,
          unadjusted_fluency=f,prosody=p,flow=flow,effective_words=mass/100).items()}|dict(
          unknown_scenarios=[round(float(low),5),round(float(high),5)])
def protected(q,cfg):
    z=bridge(q,cfg)
    val=physical(z['accuracy'],z['completion'],z['fluency'],z['prosody'])
    mult=min(1.,float(q['short'])/val) if val else 1.
    for k in ('accuracy','fluency','prosody'):z[k]*=mult
    z.update(preserved_scale=mult,before_limit=val)
    return z
