"""Independent read-only checks of the paired five-minute regression and original replay bytes."""
import json, wave
from pathlib import Path
from passage_records import digest, read_back, find_window, pcm_id, report
from stability40 import D, extract, FROZEN
from stability35 import differences
S=D/'long35'
O=D/'long40'
def read(p):
    return json.loads(p.read_text('utf-8-sig'))
def require(test,why):
    if not test:raise ValueError(why)
def check_clips(clips,wav,row):
    checked={}
    with wave.open(str(wav),'rb') as source:
        sr=source.getframerate()
        for path in map(Path,clips):
            tag=path.stem
            a,b=find_window(row,tag)
            left=round(a*sr);right=min(source.getnframes(),round(b*sr))
            source.setpos(left)
            expected=source.readframes(right-left)
            with wave.open(str(path),'rb') as cut:
                require(cut.getparams()[:3]==source.getparams()[:3],tag+' bad WAV attributes')
                require(cut.getnframes()==right-left and cut.readframes(right-left)==expected,tag+' PCM mismatch')
            require(tag not in checked and left<right,tag+' invalid replay')
            checked[tag]=dict(span=[a,b],frames=right-left,sha256=digest(path))
    return checked
def run():
    require(digest(D/'protocol40.json')==FROZEN,'protocol_change')
    lock=read(D/'protocol40.json')
    manifest=read(S/'manifest.json')
    require(digest(S/'reference.txt')==manifest['reference_sha'],'text_change')
    reports={k:read(O/k/'report.json') for k in ('cpu','cuda')}
    checked={};prev={}
    for key in ('intact','changed'):
        wav=S/(key+'.wav')
        spec=manifest['samples'][key]
        require(digest(wav)==spec['sha256'],'sample_change')
        values={};checks={}
        for dev,records in reports.items():
            item=records[key];attempt=read_back(item['receipt'])
            m=attempt['measurement']
            require(m['code']==lock['config']['versions'] and m['device']==dev,'not_in_protocol')
            require(m['wave_sha256']==spec['sha256'] and pcm_id(wav)==m['pcm_sha256'],'different_wave')
            require(Path(item['report']).read_text('utf8')==report(attempt),'inconsistent_text')
            if key=='changed':
                require(prev[dev]==attempt['first_recording_id']==attempt['previous_recording_id'],'chain')
                require(attempt['comparison_to_previous']['verified_progress'] is None,'progress_claim')
                require(item['primary']['cue']['found_repeat'] and item['primary']['cue']['skip_ids_ok'],'lost_change')
                for x in ('speech_overlap','low_energy_overlap'):
                    require(item['pause'][x]>=.8,'insufficient_pause_overlap')
                rep=item['repeat'];early,late=rep['first_attempt'],rep['second_attempt']
                require(rep['both_in_replay'][0]<=early[0] and rep['both_in_replay'][1]>=late[1],'lost_attempt')
                require(rep['scored_clip'][0]>=early[1] and rep['scored_clip'][0]<sum(late)/2<rep['scored_clip'][1],'repeat_credit')
            else:
                prev[dev]=attempt['recording_id']
            require(item['primary']['omissions']==spec['drop'] and not item['credit_on_skips'],'omission')
            require(all(m['sentences'][i]['source_range_seconds'] is None and not m['sentences'][i]['segments']
                        and m['sentences'][i]['acoustic_words']==0 for i in spec['drop']),'skip_graded')
            require(item['center_in_acoustic_range']['n']==item['spoken']==len(spec['spoken']),'sentence_drift')
            require(item['primary']['anchored']==item['primary']['joins'],'window_drift')
            require(item['valid']==item['spoken'],'missing_segments')
            values[dev]=extract(m)
            checks[dev]=check_clips(item['clips'],wav,m)
        pair=differences(values['cpu'],values['cuda'],'device')
        pair['clip_count_by_device']={k:len(c) for k,c in checks.items()}
        pair['same_exported_clips']=checks['cpu']==checks['cuda']
        pair['checks']=checks
        pair['diff_decisions']=[(i,a,b) for i,(a,b) in enumerate(zip(values['cpu']['decisions'],values['cuda']['decisions'])) if a!=b][:20]
        pair['diff_descriptors']={k:[v,values['cuda']['features'][k]] for k,v in values['cpu']['features'].items()
                                    if v!=values['cuda']['features'][k]}
        print(key,{k:v for k,v in pair.items() if k not in ('checks','diff_decisions')})
        checked[key]=pair
    checked.update(is_expert_validation=False,official_grade=None,protocol=FROZEN)
    (O/'comparison.json').write_text(json.dumps(checked,ensure_ascii=False,allow_nan=False,indent=1),'utf8')
if __name__=='__main__':run()
