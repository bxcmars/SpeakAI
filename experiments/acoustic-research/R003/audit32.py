"""Historical replication only. Calibration is copied, never adjusted."""
from audit9 import *
from tail23 import compute
def register(name,holdout='test',rep='learn'):
    c=json.loads((OUT/'cal9.json').read_text('utf8'))
    assert sha(OUT/'cal9.json')=='6a1462e167a09c90802a3c25b58ea3d704ade1c3c2c53225b3483456f7681d00'
    z=json.loads((B/'e1_e2_cal.json').read_text('utf8'))
    assert c['calibration']['weights']==z['params']['weights'] and c['params']==z['models']
    source={name:sha(B/name/'oof.npz')} if (B/name/'oof.npz').is_file() else z['source']
    info=dict(models=[name],params=c['calibration'],mean=c['train_mean'],source=source,
        notes='Frozen R003.9 calibration, diagnostic predictions only',
        fingerprints={part:sha(B/name/(part+'.npz')) for part in [holdout,rep]})
    (B/(name+'_cal.json')).write_text(json.dumps(info,indent=2,allow_nan=False),'utf8')
if __name__=='__main__':
    names=sys.argv[1:]
    for name in names:register(name)
    run(names);compute(['e1_e2']+names)
