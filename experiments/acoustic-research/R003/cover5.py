"""Word recoverability supervised exclusively by expert labels. Omit decoded edit distance."""
from completeness import *
def fit5():
    a=data('train')
    a['x']=a['x'].copy()
    a['x'][:,4]=0
    spec=fit(a,np.ones(len(a['lengths']),bool),.1)
    assert spec['coef'][4]==0
    pc=oof(a,.1)
    print('cross-speaker reference coverage error',np.mean(abs(a['gold']-pc)),np.sqrt(np.mean((a['gold']-pc)**2)))
    np.savez(OUT/'cover5.npz',**spec)
    np.savez(OUT/'cover5_oof.npz',coverage=pc)
if __name__=='__main__':fit5()
