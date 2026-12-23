"""Re-associate original immutable receipts and verify clips using sample data, without repeating ASR."""
from audit44 import lookup,compact
from capture44 import HERE,D,STORE,ensure,digest,read,dump,read_back,sources,token
from passage44 import save,validate,code
from passage_records import find_window,identity
import wave
from pathlib import Path
def check_audio(wav,clip,r):
    win=find_window(r,clip.stem)
    ensure(win is not None,'missing_replay_range')
    with wave.open(str(wav),'rb') as f,wave.open(str(clip),'rb') as g:
        rate=f.getframerate()
        lo=max(0,round(win[0]*rate));hi=min(f.getnframes(),round(win[1]*rate))
        ensure(f.getparams()[:3]==g.getparams()[:3] and hi>lo and hi-lo==g.getnframes(),'audio_range')
        f.setpos(lo)
        ensure(f.readframes(hi-lo)==g.readframes(hi-lo),'not_original_audio')
    return digest(clip)
def render_long():
    long={}
    audit=read(STORE/'paired_final.json')
    review=read(D/'long42/review43.json')['cuda']
    for key,wav,path,r in sources('long'):
        table,_=lookup(key,path,r,'cuda')
        if key=='long_trial':
            path=Path(review['receipt'])
            full=read_back(path)['measurement']
            for k in ['code','acoustic_version','segments','audio','wave_sha256','observed','transitions','article_features',
                     'phonetic_coverage','speech_breaks','independent_skip_cues','content','document']:
                ensure(full[k]==r[k],'changed_long_trial_'+k)
            details=review
        else:
            details=dict(feedback=path.with_name('回听记录.md'),coverage_report=next(path.parent.glob('声学覆盖-*.md')))
        rec=read_back(path)
        clips=sorted((path.parent/'回听').glob('*.wav'))
        checked={clip.stem:check_audio(wav,clip,r) for clip in clips}
        out=save(path,rec,table,details,clips)
        ensure(out['experimental_estimate']==audit['long']['rows'][key]['estimate'],'wrong_long_projection')
        long[key]=out|dict(recording_id=rec['recording_id'],clip_hashes=checked,receipt=str(path))
    return long
def check_cli():
    audit=read(STORE/'paired_final.json')
    ensure(audit['code']==code(),'outdated_projection')
    early=read(STORE/'paired_audit.json')['code']
    ensure(early==code()|{'article44.py':'3e9e3529542a82dc7256ce328a0b19d196d25fa2cc11b068f9f4ccfbe8ea8826'},'unknown_preflight')
    index={e['key']:e for name in ('edited','natural') for e in read(D/(name+'.json'))}
    trials={};count=0;peak=0.;invalid=[]
    checked_references={}
    for group in ('dev','contrast','natural_all'):
        rows=list(sources(group))
        for k,wav,src,r in rows:
            ensure(identity(index[k]['text'])==r['document']['text_sha256'] and index[k]['sha']==r['wave_sha256'],'manifest_pair')
        checked_references[group]=dict(rows=len(rows),distinct_texts=len(set(index[k]['text'] for k,*_ in rows)))
    for p in sorted([*STORE.glob('test-*.json'),*STORE.glob('correct-*.json')]):
        key,device=p.stem.split('-',1)[1].rsplit('-',1);q=read(p)
        r=read_back(q['receipt'])['measurement'];wav=D/index[key]['audio']
        ensure(digest(wav)==r['wave_sha256'] and r['official_score'] is r['whole_score'] is None,'input_changed')
        z=validate(read(q['estimate_data']))
        ensure(z['receipt_sha256']==digest(q['receipt']) and z['software'] in (code(),early) and digest(q['estimate_data'])==q['estimate_sha256'],'estimate_changed')
        if z['software']==early:ensure(not z['time']['retry_ranges_s'],'preflight_retry_not_certified')
        current=read_back(q['receipt'])
        required=identity(index[key]['text'])
        if current['text_sha256']!=required:
            ensure(p.name=='test-EBVS_repeat-cuda.json','unexpected_text_mismatch')
            invalid.append(dict(file=p.name,key=key,expected=required,actual=current['text_sha256'],reason='reference_not_equivalent',
                  ignored_for_stability=True,estimate=z['experimental_estimate']))
            continue
        ensure(current['text_sha256']==z['text_sha256']==r['document']['text_sha256'] and key+'-'+device not in trials,'incorrect_pair')
        ref=audit['natural_all' if key.startswith('n') else 'contrast']['rows'][key]
        ensure(z['scope']==ref['scope'],'word_counts_or_device')
        equal=z['experimental_estimate']==ref['estimate']
        if device!='cpu':ensure(equal,'different_estimate_from_cache')
        if not equal:ensure(abs(z['experimental_estimate']-ref['estimate'])<=.5,'device_mismatch')
        ensure(not q.get('clips_unavailable'),'missing_clip')
        clips={Path(c).stem:check_audio(wav,Path(c),r) for c in q.get('clips',[])}
        count+=len(clips);peak=max(peak,q.get('peak_torch_MiB',0.))
        trials[key+'-'+device]=dict(text_sha256=required,estimate_report=q['estimate_report'],receipt=q['receipt'],clips=clips,estimate=z['experimental_estimate'],
               gap=[g['source'] for g in z['omissions']],timed_bounds=[g['temporal_support']['frame_upper_bound'] for g in z['omissions'] if g['temporal_support']],
               reference=z['scope']['reference'],missing=z['scope']['missing'],unknown=z['scope']['unknown'],
               peak_mib=q.get('peak_torch_MiB'),elapsed=q.get('elapsed_with_feedback_seconds'),processing=q.get('processing'))
    ensure(len(trials)==10 and 'EBVS_repeat-cuda' in trials and 'n210-existing' in trials and trials['n106-cuda']['estimate'] is None and trials['n072-cuda']['unknown']==22,'incomplete_cli_trials')
    pairs={}
    for key in ('THV_skip_paragraph','TLV_lost_end'):
        a=trials[key+'-cuda'];b=trials[key+'-cpu']
        ensure(a['gap']==b['gap']==['acoustic_gap'] and a['clips']==b['clips'],'device_disagreement')
        pairs[key]=dict(delta=round(abs(a['estimate']-b['estimate']),5),missing=a['missing'],same_clips=True)
    ensure(trials['THV_intact-cuda']['estimate']>trials['THV_skip_paragraph-cuda']['estimate'],'direction')
    _,wav,src,r=next(item for item in sources('contrast') if item[0]=='NCC_intact')
    with wave.open(str(wav),'rb') as audio:ensure(token(r['segments'][-1])[2]-audio.getnframes()==1,'not_the_rounded_edge_case')
    ensure(len(invalid)==1 and invalid[0]['key']+'-cuda' in trials,'unresolved_input')
    out=dict(trials=trials,excluded_wrong_reference=invalid,checked_references=checked_references,verified_cli_clips=count,peak_mib=peak,pairs=pairs,tail_rounding_fixture='NCC_intact',
        whole_score_enabled=False,official_score=None,long=render_long())
    dump(STORE/'examples.json',out)
    print('cli',len(trials),count,peak,pairs)
    print('long',[(k,len(z['clip_hashes']),z['experimental_estimate']) for k,z in out['long'].items()])
if __name__=='__main__':check_cli()
