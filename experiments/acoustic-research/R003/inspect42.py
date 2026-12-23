"""Read-only near-limit validation. Keep the original 40 and the extended 42 receipts distinct."""
import json,sys
from pathlib import Path
from measure34 import D,dist,total,sha,np
from longcompare40 import check_clips
from scope41 import scope,ensure
from passage_records import read_back,pcm_id,report
from stability40 import extract
from stability35 import differences,minimal
from long_phonetic42 import trace_budget
S=D/'long42'
MANIFEST='f41c9a14b7f662c64e75ff1bee81f9a5df312d65b7f5d9b4084ca8c4067f5b01'
def load(p):return Path(p).read_text('utf-8-sig')
def read(p):return json.loads(load(p))
def metadata():
    ensure(sha(S/'manifest.json')==MANIFEST,'changed_targets')
    meta=read(S/'manifest.json')
    ensure(meta['sha']==sha(S/'trial.wav') and meta['reference_sha256']==sha(S/'reference.txt'),'inputs_changed')
    return meta
def inspect(name,meta):
    obj=read(S/(name+'.json'));attempt=read_back(obj['receipt'])
    m=attempt['measurement'];p=m['phonetic_coverage'];z=scope(m)
    ensure(attempt['article_version']==meta['version'] and m['wave_sha256']==meta['sha'] and
        attempt['text_sha256']==meta['reference_sha256'] and m['pcm_sha256']==pcm_id(S/'trial.wav'),'input_identity')
    ensure(report(attempt)==load(obj['report']),'report_drift')
    ensure(m['device']==name.split('-')[-1],'wrong_device')
    ensure(m['whole_score'] is m['official_score'] is m['research_score'] is None,'non_local')
    ensure(z['reference']==meta['original_reference_words']==2288 and len(m['document']['paragraphs'])==66
           and z['sentence_count']==308,'missing_structure')
    centers=[];hits=0;skipped=[];first=[];last=[];markers={}
    for s in m['sentences']:
        k=s['index'];span=s['source_range_seconds']
        if k in meta['drop']:
            if s['acoustic_words'] or s['segments'] or span is not None or s.get('review_only_seconds'):skipped.append(k+1)
            continue
        a,b=meta['original'][str(k)]['seconds']
        used=[m['segments'][j] for j in s['segments'] if m['segments'][j]['research_score'] is not None]
        if not used:continue
        u=used[0]['source_range_seconds'][0];v=used[-1]['source_range_seconds'][1]
        centers.append(abs((u+v-a-b)/2))
        if k<28:first.append(centers[-1])
        if k>=280:last.append(centers[-1])
        hits+=int(u<=(a+b)/2<=v)
    missing=[n-1 for n in z['unlocated_sentences']]
    events=[e for e in m['content']['events'] if e['kind'] in
             ('possible_sentence_skip','possible_paragraph_skip','possible_repetition','possible_self_correction')]
    for e in events:
        expect=e['kind'];k=e['sentence'];lo,hi=e['replay_seconds'];seg=m['sentences'][k]
        win=next((v for v in meta['anchors'] if v['kind']==expect and v['index']==k),None)
        if win:
            a,b=win['range']
            orig=meta['original'][str(k)]['seconds']
            cut=m['segments'][seg['segments'][0]]['source_range_seconds']
            markers[expect]=dict(ordinal=k+1,clip=e['id'],signal=[a,b],replay=[lo,hi],
                  contains_attempt=lo<=a<b<=hi,replay_reaches_retry=hi>orig[0],original=orig,
                  local_fragment=cut,isolates_retry=cut[0]>=b and cut[0]<sum(orig)/2<cut[1])
        else:
            locations=[s['index'] for s in m['sentences'] if s['first'] in e['reference_indices'] and s['stop']-1 in e['reference_indices']]
            ensure(locations,'unpredicted_restart')
            before=meta['original'][str(locations[0]-1)]['seconds'][1];after=meta['original'][str(locations[-1]+1)]['seconds'][0]
            markers[expect]=dict(ordinal=k+1,clip=e['id'],replay=[lo,hi],contains_join=lo<before and hi>after,spans=locations)
    pause=next(x for x in meta['anchors'] if x['kind']=='long_pause')
    tr=next(t for t in m['transitions'] if t['following']==pause['index'])
    a,b=pause['range']
    def overlap(w):
        if not w:return None
        return round(max(0.,min(b,w[1])-max(a,w[0]))/(b-a),6)
    pause=pause|dict(quiet=tr['quiet_range_seconds'],speech=tr['speech_break_range_seconds'],
              overlap_energy=overlap(tr['quiet_range_seconds']),overlap_voice=overlap(tr['speech_break_range_seconds']))
    expanded=name!='cuda'
    v=check_clips(obj['clips'],S/'trial.wav',m)
    if expanded:
        ensure(m['model']=='speakai-en-article-R003.42-long' and len(v)==12 and not obj['clips_unavailable'],'long_mode')
        ensure(all(sha(D.parent/f)==h for f,h in m['code'].items()),'different_version')
    budget=trace_budget(p['expected'],p['observed'])
    out=dict(process=m['elapsed_seconds'],duration=meta['seconds'],model=m['model'],receipt=obj['receipt'],replay=obj['report'],
        reference=z['reference'],measured=z['acoustic'],observed_expected=meta['expected_words'],coverage_warning=z['warnings'],
        all_sentences=z['sentence_count'],spoken=len(meta['original']),center_inside=total(hits,len(meta['original'])),
        center_absolute_seconds=dist(centers),first28=dist(first),last28=dist(last),unlocated=z['unlocated_sentences'],skips_with_credit=skipped,
        anchored=total(sum(v['anchored'] for v in m['joins']),len(m['joins'])),events=markers,pause=pause,clips=v,
        total_events=len(events),suspected=m['overview']['events'],peak_torch_MiB=obj.get('peak_torch_MiB'),
        phone_status=p['status'],sparse_sentences=[k+1 for k in p['unsupported_sentences']],phone_cues=m['independent_skip_cues'],
        expected_phones=p['expected'],peaks=p['observed'],matches=p['matched'],budget=budget,extension=m.get('long_alignment'),
        article_grade=None,empirical_coverage_report=obj.get('coverage_report'))
    out['content_checks']=bool(missing==meta['drop'] and not skipped and z['acoustic']==meta['expected_words'] and hits==302 and
       len(events)==len(markers)==4 and markers['possible_sentence_skip']['spans']==[232] and
       markers['possible_paragraph_skip']['spans']==list(range(60,65)) and all(v.get('contains_join',True) and
       v.get('contains_attempt',True) and v.get('replay_reaches_retry',True) and v.get('isolates_retry',True) for v in markers.values())
       and min(pause['overlap_energy'],pause['overlap_voice'])>=.8)
    out['phonetic_checks']=bool(p['status']=='measured' and p['unsupported_sentences']==meta['drop'] and
       all(t['cue']=='phones_sparse' for t in m['independent_skip_cues']) and len(m['independent_skip_cues'])==2)
    return out,m
def main(partial=False):
    meta=metadata();recs={};data={}
    for name in ('cuda','expanded-cuda','expanded-cpu'):
        if partial and not (S/(name+'.json')).is_file():continue
        out,m=inspect(name,meta);recs[name]=m;data[name]=out
        print(name,out['content_checks'],out['phonetic_checks'],out['phone_status'],out['center_absolute_seconds'],
           out['sparse_sentences'],out['anchored'],out['process'],out['budget'])
    if 'expanded-cuda' in recs:
        a,b=recs['cuda'],recs['expanded-cuda']
        before=minimal(a);after=minimal(b)
        # Numerical comparison of the unchanged local channel only. Check every old source digest as well.
        ensure(all(b['code'].get(f)==h for f,h in a['code'].items()),'different_base')
        after['code']=before['code']
        c=differences(before,after,'identity')
        c.update(same_raw_segments=a['segments']==b['segments'],same_content=a['content']==b['content'],
                 same_sentence_locations=a['sentences']==b['sentences'],same_transitions=a['transitions']==b['transitions'],
                 same_pauses=a['speech_breaks']==b['speech_breaks'] and a['pauses']==b['pauses'])
        data['base_vs_extended']=c
        print('old_local_vs_new',str(c)[:470])
    if 'expanded-cpu' in recs and 'expanded-cuda' in recs:
        a,b=recs['expanded-cpu'],recs['expanded-cuda']
        c=differences(extract(a),extract(b),'device')
        c.update(phone_path_identical=a['phonetic_coverage']==b['phonetic_coverage'],
          same_exported_clips=data['expanded-cpu']['clips']==data['expanded-cuda']['clips'])
        data['device']=c;print('cpu_cuda',str(c)[:470])
    (S/('check-partial.json' if partial else 'check.json')).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1),'utf8')
if __name__=='__main__':main('--partial' in sys.argv)
