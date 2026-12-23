"""Counterfactual audit of calibration at fixed acoustic quality when support varies."""
from pathlib import Path
import sys,json,numpy as np
from probe_report import age_map,load_rows
D=Path(__file__).resolve().parent
def run(v,part):
    import fit7 as ft7,fit5 as ft5
    ft=ft5 if v in ['5','6'] else ft7
    q=json.loads((D/f'cal{v}.json').read_text('utf8'))
    name='train' if part=='train' else 'test'
    if name=='test' and ft==ft5:
        # Avoid reopening compressed feature files in the completeness loop for each row.
        from occupancy_fit import original
        import completeness
        completeness.data=original
    a=ft.tensors(q['params'],name=='train')
    z=q['calibration']
    out=np.stack([ft.calibrated(*a[:4],np.full(len(a[-1]),c),z) for c in range(101)],axis=-1)
    changes=np.diff(out)
    rates=out[:,100]-out[:,50]
    print(v,part,'inverted',np.mean((changes<-.001).any(1)),np.mean((changes[:,75:]<-.001).any(1)),'slope',np.round(np.percentile(changes,[0,1,50,99,100]),3),'change',np.round(np.percentile(rates,[0,25,50,75,100]),2))
    y=np.array([r['y'][0] for r in load_rows() if (r['part']=='test')==(part=='test')])
    sel=y<40
    x=ft.calibrated(*a,z)
    avg=out[:,100]*(.2+.008*a[-1])
    print('diagnostic',round(max(abs(out[:,100]-x)),3),'low',round(np.maximum(x[sel]-y[sel],0).mean(),2),'proportional',round(np.maximum(avg[sel]-y[sel],0).mean(),2))
    return dict(version=v,part=part,n=len(x),inverted=int(sum((changes<-.001).any(1))),inverted_top=int(sum((changes[:,75:]<-.001).any(1))),slope=np.percentile(changes,[0,1,50,99,100]).tolist())
if __name__=='__main__':
    result=[run(v,part) for part in ['train','test'] for v in ['5','6','7']]
    (D/'coverage_audit.json').write_text(json.dumps(result,indent=2),'utf8')
