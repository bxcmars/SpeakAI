from corpus import *
def audit():
    r=load_rows()
    allc=[];alle=[];missing=Counter();spans=Counter()
    for z in r:
        raw=z['raw']
        ratings=z['raters']
        target,acc,flu,pros,com=ratings
        coverage=(np.array([w['accuracy'] for w in raw['words']])>=2).mean(0)
        allc.extend(abs(coverage-com/100))
        derived=.8*acc*com/100+.1*(flu+pros)
        alle.extend(abs(derived-target))
        missing[(z['part'],'lowCoverage')]+=int(com.mean()<80)
        missing[(z['part'],'lowScore')]+=int(target.mean()<20)
        missing[(z['part'],'words')]+=len(raw['words'])
        missing[(z['part'],'wordRatersBelow2')]+=int((np.array([w['accuracy'] for w in raw['words']])<2).sum())
    print(len(allc),max(allc),len(alle),max(alle))
    print(missing)
    assert np.max(allc)<.00501 and np.max(alle)<.05001
    for part in ['fit','dev','test']:
        y=np.array([q['raters'] for q in r if q['part']==part])
        print(part,summary(reliability(y[:,0,:])))
        print('independent pair positions',np.round([np.ptp(y[:,0,[j,k]],axis=1).mean() for j in range(5) for k in range(j)],3))
if __name__=='__main__':audit()

