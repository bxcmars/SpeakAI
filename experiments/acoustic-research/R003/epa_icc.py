"""EpaDB two-annotator interval-model sensitivity and ordinal agreement on published train recordings."""
from epa_probe import DIR,read_rating,OUT,json,np,Counter
from validation import icc_stats,clustered_icc
from sklearn.metrics import cohen_kappa_score
def pairs():
    base=DIR/'materials/train'
    records=[]
    for p in sorted(base.glob('*/annotations_2/*.TextGrid')):
        s=p.parent.parent.name
        a=p.parent.parent/'annotations_1'/p.name
        records.append((s,p.stem,read_rating(a),read_rating(p)))
    assert len(records)==114 and len({v[0] for v in records})==29
    return records
def run():
    q=pairs()
    sp=np.array([r[0] for r in q])
    x=np.array([r[2:] for r in q])
    grade=icc_stats(x,verified_design=True)
    ci=clustered_icc(x,sp,reps=2500)
    counts=np.zeros((5,5),int)
    np.add.at(counts,(x[:,0]-1,x[:,1]-1),1)
    result=dict(source='EpaDB train, all published dual ratings. Fixed annotator 1 and annotator 2 as described by Vidal et al. 2019. No model outputs.',
        endpoint='1 to 5 perceptual nativeness. ICC assumes equally spaced levels for diagnosis only. Does not attest overall-grade reliability.',
        speakers=len(set(sp)),item_counts=Counter(map(int,Counter(sp).values())),ratings=grade,by_speaker_bootstrap=ci,confusion=counts.tolist(),
        exact=float((x[:,0]==x[:,1]).mean()),linear_weighted_kappa=float(cohen_kappa_score(*x.T,weights='linear')),
        quadratic_weighted_kappa=float(cohen_kappa_score(*x.T,weights='quadratic')))
    (OUT/'epa_reliability.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
    print(grade,ci,result['exact'],result['quadratic_weighted_kappa'])
if __name__=='__main__':run()
