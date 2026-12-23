"""Check the normal CLI path through two separate device runs and the persisted waveform clips."""
from pathlib import Path
import wave,sys,json
from frames import OUT,sha
from passage_records import read_back,find_window,comparison
from stability35 import differences,minimal
D=OUT/'passage34'
def check(path,src,expected_missing=None):
    z=json.loads(path.read_text('utf-8-sig'))
    item=read_back(z['receipt'])
    row=item['measurement']
    assert sha(src)==row['wave_sha256'] and z['clips'] and z['clips_unavailable']==(expected_missing or [])
    for file in z['clips']:
        target=Path(file)
        a,b=find_window(row,target.stem)
        with wave.open(str(src),'rb') as f,wave.open(str(target),'rb') as g:
            assert f.getparams()[:3]==g.getparams()[:3]
            start,end=round(f.getframerate()*a),round(f.getframerate()*b)
            f.setpos(start)
            assert g.getnframes()==end-start and f.readframes(end-start)==g.readframes(g.getnframes())
    return item
def main():
    metrics={}
    for k,src in [('',D/'natural/006.wav'),('-skip',D/'edited/YBAA_skip_paragraph.wav')]:
        a,b=[check(OUT/('cli38'+k+'-'+dev+'.json'),src) for dev in ('cpu','cuda')]
        u,v=a['measurement'],b['measurement']
        assert b['previous_recording_id']==b['first_recording_id']==a['recording_id']
        c=comparison(a,b)
        assert c['kind']=='same_audio' and c['verified_progress'] is None and c['same_measurement_version']
        w=differences(minimal(u),minimal(v),'device')
        w.update(cues_equal=u['independent_skip_cues']==v['independent_skip_cues'],
             speech_pauses_equal=u['speech_breaks']==v['speech_breaks'],peak_match_counts=[r['phonetic_coverage']['matched'] for r in (u,v)],
             original_pcm_slice_checks=8,official=None)
        print(src.name,w,flush=True)
        metrics[src.name]=w
    (D/'cli38_checks.json').write_text(json.dumps(metrics,indent=1),'utf8')
if __name__=='__main__':main()
