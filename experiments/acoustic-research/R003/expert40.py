"""Separate train and evaluate entry, requiring published holistic expert grades for whole articles.
No code path here changes the app, writes production grades or self-certifies the human review.
"""
from overlap40 import A,D,OUT,sha,MAN
from frames import np,json,Path
from passage_records import read_back
from rated40 import descriptors,check_matrix,FIELDS,split_audit,fit_ridge,predict,assess,repeat_stats
from validation import icc_stats,clustered_icc
from collections import Counter
import sys,re,hashlib,argparse
LOCK='c802b37efd13119130cb4a6a7b86e1ef7922d53f6410e408393aa8597fbaba92'
from panel41 import original_panel,parse_json
from scope41 import scope
from passage_records import pcm_id
def read_json(p):return parse_json(Path(p).read_text('utf-8-sig'))
def guard():
    p=A/'prior.json'
    if sha(p)!='c2537948fd0fe93deb450701bd37cb1583af760be7e5820e4ffa3d79c1a967b3':raise ValueError('known_sources_changed')
    return read_json(p)
def guarded_sources():
    known=guard()
    trial=D/'long42/trial.wav'
    wave=sha(trial);pcm=pcm_id(trial)
    if wave!='3eea01ab3bc0db68a88ddd1ad38c873a73f3951034be4c8e03ed3d42250009a5' or pcm!='ae8b4cfe3f451df290d2cb07ca1c74ded3e8dd4bb714d2c2205591c87560a5ec':
        raise ValueError('additional_control_changed')
    if wave in known['wave'] or pcm in known['pcm']:raise ValueError('control_already_registered')
    known['wave'][wave]=['long42_control']
    known['pcm'][pcm]=['long42_control']
    return known
def foreign(known):return known['summary']['across_sets']
def inventory():
    known=guarded_sources()
    short=read_json(MAN)['recordings']
    natural=read_json(D/'natural.json')
    edited=read_json(D/'edited.json')
    ungraded=natural+edited
    if not all(u.get('labels') is None for u in ungraded):raise ValueError('new_source_needs_audit')
    hist=read_json(OUT/'review_status.json')
    return dict(known_records=sum(known['summary']['counts'].values()),short_scope_only=len(short),continuous_reading=len(natural),
        continuous_texts=len(set(e['text'] for e in natural)),constructed=len(edited),long_engineering_examples=2,
        available_passage_panels_in_audited_sets=0,generated_ratings=0,manual_task_status=hist['status'],
        prior=known['summary'],known_hash=sha(A/'prior.json'),whole_scoring_enabled=False,
        supplemental_control_count=1,additional_exclusion='long42_control',screened_records_including_addendum=sum(known['summary']['counts'].values())+1,
        distinct_pcm_including_addendum=len(known['pcm']),
        remaining=['matching_public_holistic_panel','independent_validation','expert_rated_true_rereading','human_review'])
def compatible_measurement(m,cfg):
    if m['acoustic_inventory']!='8e62db3cee087d3e68a04ee74bd6f89c9188b900bf46a7c3d61bafadb16af211' or m['recognizer_inventory']!='3063c0bac631441ac6c6de4948971a52645a39c99d3d842ee6331411b94b4a34':return False
    if m['model']==cfg['model']:
        return m['code']==cfg['config']['versions'] and 'long_alignment' not in m
    if m['model']!='speakai-en-article-R003.42-long':return False
    version=identity(json.dumps(m['code'],sort_keys=True))
    if version!='c534033eb5f6e1d629fbbc2dd87578054b706290e799a4f12716505693495e1a':return False
    p=m.get('phonetic_coverage',{})
    return (m.get('long_alignment',{}).get('source_status')=='sequence_too_long'
            and (1+p.get('expected',0))*(1+p.get('observed',0))>60_000_000)
def eligible_audio(path,known):
    if sha(D/'protocol40.json')!=LOCK:raise ValueError('engine_protocol_change')
    q=read_back(path)
    m=q['measurement'];wave=m['wave_sha256'];pcm=m.get('pcm_sha256')
    if not wave or not pcm:raise ValueError('missing_audio_identity')
    if wave in known['wave'] or pcm in known['pcm']:raise ValueError('prior_waveform')
    cfg=read_json(D/'protocol40.json')
    if (not compatible_measurement(m,cfg) or m['acoustic_deployment']!=cfg['config']['runtime9']
          or q['reader_sha256']!=cfg['program']['passage.py'] or q['report_sha256']!=cfg['program']['passage_records.py']):raise ValueError('version_mismatch')
    if len(m.get('document',{}).get('sentences',[]))<2:raise ValueError('not_a_passage')
    if m['document']['text_sha256']!=q['text_sha256']:raise ValueError('mismatched_document')
    return q
def card(d):
    if d.get('task')!='whole_reading' or d.get('score')!='expert_overall_pronunciation' or d.get('language')!='en':
        raise ValueError('wrong_construct')
    if d.get('elicitation')!='natural_continuous_reading' or d.get('rating_source')!='original_independent_experts':
        raise ValueError('no_original_expert_coverage')
    if d.get('normalization')!='published_linear':raise ValueError('unverified_rating_scale')
    for k in ('release_url','rubric_url'):
        if not re.fullmatch(r'https://[^/\s]+/\S+',d.get(k,'')):raise ValueError('missing_source')
    for k in ('release_id','rubric_id','rater_design','upstream_overlap','source_ratings_sha256'):
        if not isinstance(d.get(k),str) or not d[k].strip():raise ValueError('incomplete_provenance')
    if not re.fullmatch('[a-f0-9]{64}',d['source_ratings_sha256']):raise ValueError('bad_source_digest')
    if not isinstance(d.get('scale'),list) or len(d['scale'])!=2:raise ValueError('unknown_scale')
    return d
def check_pairs(rows,pairs):
    ids={x['id']:i for i,x in enumerate(rows)}
    indices=[];seen=set()
    for a,b in pairs:
        if a not in ids or b not in ids or frozenset((a,b)) in seen:raise ValueError('invalid_repeat_list')
        i,j=ids[a],ids[b];u,v=rows[i],rows[j]
        if (any(u[k]!=v[k] for k in ('speaker','text','version')) or any(u[k]==v[k] for k in ('pcm','wave'))):
            raise ValueError('not_separate_matching_readings')
        indices.append((i,j));seen.add(frozenset((a,b)))
    return indices
def checked_file(root,f):
    if not isinstance(f,str) or f.startswith(('\\\\','//')):raise ValueError('local_study_files_only')
    p=(root/f).resolve(strict=True)
    if root.resolve() not in p.parents or not p.is_file():raise ValueError('outside_public_data_area')
    return p
def identity(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
def data(file,part):
    src=checked_file((OUT/'external').resolve(),file)
    d=card(read_json(src))
    if d.get('partition')!=part or not d.get('records'):raise ValueError('partition_mismatch')
    labels=checked_file(src.parent,d.get('source_ratings_file'))
    if sha(labels)!=d['source_ratings_sha256']:raise ValueError('ratings_source_changed')
    originals=original_panel(labels,d)
    if sha(labels)!=d['source_ratings_sha256']:raise ValueError('source_changed_during_check')
    lo,hi=d['scale']
    known=guarded_sources();rows=[];x=[];y=[];labels_matrix=[];age=[];why=[]
    for e,panel in zip(d['records'],originals,strict=True):
        if not re.fullmatch('[a-f0-9]{32}',e.get('receipt_id','')):raise ValueError('missing_receipt')
        q=eligible_audio(D/'runs'/e['receipt_id']/'receipt.json',known)
        m=q['measurement']
        for k in ('id','speaker','source_row'):
            if not isinstance(e.get(k),str) or not e[k].strip():raise ValueError('unknown_recording_or_speaker')
        if e.get('wave_sha256')!=m['wave_sha256'] or e.get('text_sha256')!=q['text_sha256']:raise ValueError('unpaired_audio_or_text')
        audio=checked_file(src.parent,e['audio'])
        if sha(audio)!=e['wave_sha256'] or pcm_id(audio)!=m['pcm_sha256']:raise ValueError('audio_replaced')
        audit=scope(m)
        row=dict(id=e['id'],speaker=e['speaker'],origin=d['release_id'],wave=m['wave_sha256'],pcm=m['pcm_sha256'],
              text=q['text_sha256'],version=q['article_version'],label_id=e['source_row'],engine=m['model'],
              evidence={k:audit[k] for k in ('reference','acoustic','observed_without_evidence','no_reference_alignment',
                   'unassessable','sentence_count','sentence_local','warnings')})
        rows.append(row)
        labels_matrix.append(panel)
        y.append(float(check_matrix([panel],lo,hi).mean()))
        f=descriptors(m);x.append([f[k] if f else None for k in FIELDS])
        why.append(None if f else m['reason'])
        age.append(e.get('age_group','unknown'))
    for k in ('id','wave','pcm','label_id'):
        if len({e[k] for e in rows})!=len(rows):raise ValueError('duplicate_'+k)
    if not set(age)<={'minor','adult','unknown'}:raise ValueError('unknown_age_group')
    return d,rows,np.asarray(x,float),np.asarray(y,float),labels_matrix,np.asarray(age),why,sha(src)
def versions():
    return {f:sha(OUT/f) for f in ('expert40.py','rated40.py','validation.py','whole37.py','overlap40.py','panel41.py','scope41.py','reading42.py','long_phonetic42.py','passage42.py')}
def publish_local(name,record):
    text=json.dumps(record,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=1)
    path=A/(name+'-'+identity(text)[:18]+'.json')
    if path.exists():
        if path.read_text('utf8')!=text:raise ValueError('archive_mismatch')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print(path.name,sha(path))
    return path
def train(file):
    d,rows,x,y,panel,age,why,digest=data(file,'train')
    mask=np.isfinite(x).any(axis=1)
    model=fit_ridge(x[mask],y[mask],np.asarray([u['speaker'] for u in rows])[mask])
    return publish_local('train',dict(state='research_fit_only',official_enabled=False,fields=list(FIELDS),model=model,
         source_digest=digest,program=versions(),engine=LOCK,prior_digest=sha(A/'prior.json'),all_training_fixed_mean=float(y.mean()),engine_counts=dict(Counter(x['engine'] for x in rows)),
         n=len(y),usable=int(mask.sum()),excluded_reasons=dict(Counter(v for v in why if v)),under40=int((y<40).sum()),
         rubric=d['rubric_id'],rating_file=d['source_ratings_sha256'],known_rows=rows))
def evaluate(file,filename):
    version=checked_file(A.resolve(),filename)
    model=read_json(version)
    if (version.name!='train-'+identity(version.read_text('utf8'))[:18]+'.json' or model['program']!=versions()
      or model['engine']!=LOCK or model['prior_digest']!=sha(A/'prior.json') or model['fields']!=list(FIELDS)):raise ValueError('different_fitted_version')
    d,rows,x,y,panel,age,why,digest=data(file,'evaluation')
    overlap=split_audit(model['known_rows'],rows)
    if (model['rating_file']==d['source_ratings_sha256'] or overlap['overlap']['origin']) and set(u['label_id'] for u in model['known_rows'])&set(u['label_id'] for u in rows):
        raise ValueError('reused_rating_rows')
    if model['rubric']!=d['rubric_id'] or overlap['blocked']:raise ValueError('not_comparable_or_not_independent')
    sp=np.asarray([u['speaker'] for u in rows]);mask=np.isfinite(x).any(1)
    p=np.full(len(y),np.nan)
    if mask.any():p[mask]=predict(model['model'],x[mask])
    score=assess(y,p,sp,age,model['all_training_fixed_mean'])
    warned=np.asarray([bool(u['evidence']['warnings']) for u in rows])
    # The evaluation population and all low-grade denominators are unchanged.
    scope_slices={}
    for tag,subset in [('coverage_warning',warned),('no_coverage_warning',~warned)]:
        scope_slices[tag]=assess(y[subset],p[subset],sp[subset],age[subset],model['all_training_fixed_mean']) if subset.any() else None
    # A stable naming convention in a table is not proof of a crossed design.
    reliability=None
    if len({tuple(sorted(m)) for m in panel})==1 and len(panel[0])>=2 and len(panel)>=2:
        q=check_matrix(panel,*d['scale'])
        reliability=icc_stats(q,verified_design=False)
        reliability['documented_design']=d['rater_design']
        if len(set(sp))>=2:reliability['clustered']=clustered_icc(q,sp)
    repeats={}
    for k in ('matched_repetitions','rated_change_pairs'):
        pairs=check_pairs(rows,d.get(k,[]));repeats[k]=repeat_stats(y,p,sp,pairs)
        counts=Counter(i for pair in pairs for i in pair)
        repeats[k].update(unique_recordings=len(counts),recordings_in_multiple_pairs=sum(c>1 for c in counts.values()))
    return publish_local('result',dict(state='research_only_pending_external_and_human_review',official_enabled=False,
        sources=dict(training=sha(version),evaluation=digest,upstream_overlap=d['upstream_overlap']),overlap=overlap,
        engine_counts=dict(Counter(x['engine'] for x in rows)),conditional_reliability=reliability,performance=score,repeats=repeats,coverage_strata=scope_slices,
        raw_panel=dict(source_sha256=d['source_ratings_sha256'],file_and_rows_matched=True,
             manual_source_review=None,rating_counts=dict(Counter(map(len,panel))),verified_crossed_design=False),
        missing=dict(Counter(i for i in why if i)),low_missing=dict(Counter(why[i] for i in np.flatnonzero((y<40)&~mask))),
        records=[dict(id=r['id'],expert_mean=float(y[i]),prediction=float(p[i]) if mask[i] else None,
                reason=why[i],evidence=r['evidence']) for i,r in enumerate(rows)]))
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    acts=cli.add_subparsers(dest='command',required=True)
    acts.add_parser('inventory')
    fit=acts.add_parser('train');fit.add_argument('public_train_json')
    val=acts.add_parser('evaluate');val.add_argument('public_evaluation_json');val.add_argument('frozen_model')
    args=cli.parse_args()
    if args.command=='inventory':publish_local('inventory',inventory())
    elif args.command=='train':train(args.public_train_json)
    else:evaluate(args.public_evaluation_json,args.frozen_model)
