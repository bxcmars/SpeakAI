from optional_fit9 import *
from span_eval11 import details
from missing_features15 import word_effects
from types15 import make_inputs,predict as types
def add(part):
    src=np.load(B/(part+'.npz'))
    if part=='missing15':
        pred=src['p']
    else:
        pred=types(make_inputs(src),dict(np.load(B/'phone_types15.npz')))
    return word_effects(pred,src['wi'],src['n'],src['nw'])
def metrics15(d,y0,y1,key,part):
    rows=[]
    for name,v in [('previous',y0),('phone',y1)]:
        z=score(name+' '+key,d,v)
        truth=np.load(OUT/f'targets_{part}.npz')['wf'] if key=='real' else None
        z['cases']=details(d,v,truth)
        print('  ',name,[(k,vv['hits'],vv['false']) for k,vv in z['cases'].items()])
        rows.append(z)
    return rows
def run():
    a,b=inputs()
    a['x']=np.c_[a['x'],add('train')]
    b['x']=np.c_[b['x'],add('missing15')]
    fold=np.load(OUT/'cleanfolds/oof0.npz')['fold']
    old=np.load(B/'optional_oof.npz')
    new={k:old[k].copy() for k in ('real','aug')}
    for i in range(5):
        p=fit(a,b,fold!=i)
        for key,d,m in [('real',a,fold),('aug',b,np.repeat(fold,2))]:
            u=np.repeat(m==i,d['lengths'])
            new[key][1,u]=getp(p,d['x'][u])
        print('speaker-fold',i,flush=True)
    report={}
    for key,d in [('real',a),('aug',b)]:
        report[key]=metrics15(d,old[key],new[key],key,'train')
    u,v=report['real'];r,t=report['aug']
    keep=v['mae']<=u['mae']+.01 and v['false_gap']<=u['false_gap'] and t['mae']<r['mae']
    report['advance']=keep
    print('advance',keep,flush=True)
    (B/'missing15_train_stats.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
    np.savez(B/'missing15_oof.npz',**new)
    if keep:np.savez(B/'missing15_detector.npz',**fit(a,b,fold>=0))
def test():
    assert json.loads((B/'missing15_train_stats.json').read_text('utf8'))['advance']
    p=dict(np.load(B/'missing15_detector.npz'))
    a=original('test')
    old=np.load(B/'optional_score_test.npz')
    raw=np.load(B/'optional_test.npz')
    assert np.array_equal(a['ids'],raw['ids'])
    v=getp(p,np.c_[a['x'],raw['x'],add('test')])
    table=metrics15(a,[old['low'],old['p']],[old['low'],v],'real','test')
    (B/'missing15_test_stats.json').write_text(json.dumps(table,indent=2,allow_nan=False),'utf8')
    np.savez(B/'missing15_test.npz',p=v,low=old['low'])
if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':run()
    else:test()
