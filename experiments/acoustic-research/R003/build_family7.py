"""Derive the isolated evaluation code from V5; the frozen V5 runtime and its evidence stay untouched."""
from pathlib import Path
D=Path(__file__).resolve().parent
def source(a):return (D/(a+'.py')).read_text('utf-8-sig')
def new(a,content):
    file=D/(a+'.py')
    if not file.exists():file.write_text(content,'utf8')
    else:assert file.read_text('utf8')==content
def modify(s,changes):
    for a,b in changes:
        if a not in s:raise ValueError(a)
        s=s.replace(a,b)
    return s
x=source('fit5')
x=modify(x,[('from scale5 import','from scale7 import'),("FOLDERS={","FOLDERS={'J':'invariant_voice_large','K':'invariant_voice_bert',"),
            ('def tensors(ids,train=True):','def tensors(ids,train=True,aug=False):'),
            ("z[s].astype(float)","z[('alt_' if aug else '')+s].astype(float)")])
start=x.index('    if train:coverage=')
end=x.index('    return (sent',start)
x=x[:start]+'''    name='aug' if aug else split
    coverage=np.load(OUT/('occupancy_'+name+'.npz'))['coverage']
    risk=np.full((*word.shape,2),np.nan)
    for i,j in enumerate([4,6]):
        with np.load(OUT/f'crit{j}_{name}.npz') as q:
            assert np.array_equal(target['nw'],q['n'])
            risk[:,:,i][~padding]=q['p']
    ordinal=np.concatenate([ordinal,risk],-1)
'''+x[end:]
x=x[:x.index("if __name__=='__main__'")]
new('fit7',x)
x=modify(source('lock5'),[('from fit5 import','from fit7 import'),('from scale5 import single_prediction','from scale7 import single_prediction,word_signal'),
    ("version='5',heads=('L0','L2')","version,heads"),("conf=ordinal[:,:,1][np.isfinite(ordinal[:,:,1])]","conf=word_signal(ordinal)[np.isfinite(ordinal[:,:,1])]"),
    ("result['cover_sha256']=sha(OUT/'cover5.npz')","""result['cover_sha256']=sha(OUT/'occupancy_frozen.npz')
    result['additional']={n:sha(OUT/n) for n in ('crit4_params.npz','crit6_params.npz','support_trial.npz','phone_margin.py','scale7.py','occupancy.py','word_forest.py')}"""),
    ("if __name__=='__main__':choose()","if __name__=='__main__':choose(sys.argv[1],sys.argv[2:])")])
new('lock7',x)
x=modify(source('eval5'),[('from fit5 import *','from fit7 import *\nfrom scale7 import word_signal'),('ords=values[2][:,:,1]','ords=word_signal(values[2])'),
    ("assert c['cover_sha256']==sha(OUT/'cover5.npz')","assert c['cover_sha256']==sha(OUT/'occupancy_frozen.npz')\n    assert all(sha(OUT/k)==v for k,v in c['additional'].items())")])
new('eval7',x)
