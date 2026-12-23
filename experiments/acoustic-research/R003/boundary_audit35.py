"""Measure replay coverage and whether known silence is captured, including partial intervals."""
from measure34 import read_runs,dist,D,sys,json,sha,total,np
from frames import read
from pauses35 import supplemental
from passage_records import word_window
def run(folder,partial=False):
    meta,pairs=read_runs(folder,partial)
    raw=[];new=[];rows=[];shift=[];replays=[];corrections=[];changed=[]
    for ex,r in pairs:
        if ex['kind'] not in ('intact','long_pause','continuous_reading') or not r['transitions']:continue
        p=D/ex['audio'];assert sha(p)==r['wave_sha256']
        x=read(p)
        original=r['transitions'].copy()
        updates=supplemental(r,x)
        for i in updates:
            a,b=r['transitions'][i]['quiet_range_seconds']
            changed.append(dict(case=ex['key'],transition=i,range=[a,b],was=original[i]['quiet_seconds'],now=r['transitions'][i]['quiet_seconds']))
            if ex['kind']=='continuous_reading':continue
        if ex['kind']=='continuous_reading':continue
        if ex['kind']=='intact':
            from article_text34 import paired,normalize
            for src in ex['aligned_words']:
                s=r['document']['sentences'][src['index']]
                w=[normalize(c['text']) for c in r['document']['words'][s['first']:s['stop']]]
                g=src['words'];z=[normalize(y[0]) for y in g]
                for i,j in paired(w,z,set()):
                    if i is None or j is None or w[i]!=z[j]:continue
                    ix=s['first']+i;link=r['content']['links'][ix]
                    if link['mode']!='matched' or 'acoustic_replay' not in link:continue
                    u,v=link['acoustic_replay'];a,b=word_window(r,ix);lo,hi=g[j][1:]
                    mid=(lo+hi)/2
                    replays.append([u<=mid<=v,a<=mid<=b,u<=lo+.04 and v>=hi-.04,a<=lo+.04 and b>=hi-.04])
        for k,(i,j) in enumerate(zip(ex['utterances'],ex['utterances'][1:])):
            if ex['kind']=='long_pause' and j['index']!=7:continue
            lo=i['seconds'][1];hi=j['seconds'][0]
            def calculate(edges):
                edge=next((e for e in edges if e['previous']==i['index'] and e['following']==j['index']),{})
                a,b=edge.get('quiet_range_seconds') or [0.,0.]
                return max(.0,min(b,hi)-max(a,lo))/(hi-lo)
            u=calculate(original);v=calculate(r['transitions'])
            if ex['kind']=='long_pause':
                shift.append([u,v]);continue
            raw.append(u);new.append(v)
            if u<.8 or v<.8 or abs(u-v)>.01:
                rows.append(dict(key=ex['key'],prev=k,expected_seconds=[lo,hi],raw=u,supplemental=v))
    res=dict(partial=partial,phase='posthoc_audit_only',source=folder,original=total(sum(v>=.8 for v in raw),len(raw)),
        physical=total(sum(v>=.8 for v in new),len(new)),raw_coverage=dist(raw),physical_coverage=dist(new),
        worse=sum(b<a-1.e-6 for a,b in zip(raw,new)),gaps_to_check=rows,changed=changed,
        playback={k:total(sum(v[j] for v in replays),len(replays)) for j,k in enumerate(['raw_center','context_center','raw_whole','context_whole'])},
        long_check=dict(raw=dist([x[0] for x in shift]),supplemental=dist([x[1] for x in shift])))
    print(folder,res['original'],res['physical'],'worse',res['worse'],'window stats',res['playback'],'changes',len(changed),flush=True)
    (D/(folder+('_temp' if partial else '')+'_pauses35.json')).write_text(json.dumps(res,indent=1,allow_nan=False),'utf8')
    return res
if __name__=='__main__':run(sys.argv[1],'--partial' in sys.argv)
