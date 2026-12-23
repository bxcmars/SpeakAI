"""Human S and D labels are audited separately. No human overall scores exist here."""
from arctic_eval import *
from measure9 import B,scores_of
from fit9 import combine
def targets():
    data=np.load(B/'arc.npz')
    rows=json.loads((D/'corpus.json').read_text('utf8'))
    prompts=json.loads((D/'locked.json').read_text('utf8'))['selection']
    assert np.array_equal([r['id'] for r in rows],data['ids'])
    n=data['n'];nw=data['nw'];tar=data['tar'];wi=data['wi']
    p=np.full((len(n),max(n)),-1)
    w=np.full((len(n),20),-1)
    counts=Counter()
    offset=0
    for i,r in enumerate(rows):
        grid=D/'corpus'/r['speaker']/(r['prompt']+'.TextGrid')
        assert sha(grid)==r['annotation_sha']
        a=textgrid.openTextgrid(str(grid),includeEmptyIntervals=False)
        terms=a.getTier('words').entries
        ref=words(prompts[r['group']][r['prompt']])
        assert len(ref)==nw[i]
        indices=tar[offset:offset+n[i]]
        loc=wi[offset:offset+n[i]]
        offset+=n[i]
        if [''.join(words(v.label)) for v in terms]!=ref:
            counts['transcript_different']+=1;continue
        counts['same_sentences']+=1
        units=defaultdict(list)
        for unit in a.getTier('phones').entries:
            items=[x.strip().upper() for x in unit.label.split(',')]
            tag=items[-1] if len(items)>1 else 'C'
            sym=re.sub('[012]','',items[0])
            if sym not in V or tag not in ('C','S','D'):continue
            group=[j for j,z in enumerate(terms) if z.start<=(unit.start+unit.end)/2<z.end]
            if len(group)==1:units[group[0]].append((V[sym],dict(C=0,S=1,D=2)[tag]))
        for j in range(nw[i]):
            if not units[j]:continue
            key,values=zip(*units[j])
            w[i,j]=int(any(values))
            if tuple(indices[loc==j])!=key:
                counts['unresolved_word']+=1;continue
            p[i,np.flatnonzero(loc==j)]=values
    print('AP task audit',counts,'word',int((w>=0).sum()),'phone',int((p>=0).sum()),'S',int((p==1).sum()),'D',int((p==2).sum()))
    assert (w>=0).sum()==2516 and (p>=0).sum()==7977 and (p>0).sum()==1111
    return rows,w,p
def report(y,q):
    m=y>=0
    return scores_of(y[m]>0,q[m],round(.06*m.sum()))
def run(models):
    rows,w,p=targets()
    out={}
    for name in models:
        pred=combine(name.split('_'),'arc')
        ph=pred['phones'][:,:,0]
        if (B/f'{name}_arc_deletion.npz').exists():deletion=np.load(B/f'{name}_arc_deletion.npz')['risk']
        else:deletion=ph
        word=pred['ordinal'][:,:,1]
        d=dict(words=report(w,word),phone=report(p,ph),substitution=report(np.where(p==2,-1,p),ph),
           omission=report(np.where(p==1,-1,p),deletion),omission_all=report(np.where(p==1,0,p),deletion))
        print(name,*[(k,round(z['ap'],4),z['hits'],z['count']) for k,z in d.items()])
        out[name]=d
    (B/('arc_'+'-'.join(models)+'.json')).write_text(json.dumps(out,allow_nan=False,indent=2),'utf8')
if __name__=='__main__':run(sys.argv[1:])
