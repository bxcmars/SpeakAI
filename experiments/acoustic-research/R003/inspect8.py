"""Inspect where estimated activity and evidence disagree. Uses labels only for analysis."""
from probe_report import age_map
from corpus import *
def analyze(split):
    with np.load(OUT/f'presence8_{split}.npz') as z:
        ids=z['ids']
        b=z['levelled']
    rows=[r for r in load_rows() if (r['part']=='test')==(split=='test')]
    assert ids.tolist()==[r['id'] for r in rows]
    young=age_map()
    child=np.array([young[r['speaker']]<18 for r in rows])
    pred=np.load(OUT/('selected7.npz' if split=='test' else 'oof7.npz'))
    p=pred['p']
    c=pred['completion' if split=='test' else 'coverage']
    y,acc,flu,pros,co=np.stack([r['y'] for r in rows]).T
    n,v=b.T[:2]
    ratios=b[:,[2,3,6,8,10,12,13,14,15]]/np.c_[v,v,v,v,v,n,v,n,v]
    print(split,'phon/phon64/activity/S15/S50/H/Hv/Z/Zv')
    for sel in [(co>=95),(co>=95)&child,(co>=95)&(y<60)]:
        print(sel.sum(),np.round(np.percentile(ratios[sel],[0,1,5,50],axis=0),3))
    for i in np.where((co<80)|((y<40)&(p-y>20)))[0]:
        print(ids[i],int(child[i]),'y.p',round(y[i],1),round(p[i],1),'compl', round(co[i]),round(c[i]),'n.v',int(n[i]),int(v[i]),'sec',b[i,[2,3,6,8,10]].round(2),'h.z',b[i,12:].astype(int), rows[i]['reference'])
if __name__=='__main__':
    for group in ['train','test']:analyze(group)
