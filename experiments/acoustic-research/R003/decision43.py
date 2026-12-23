"""Article presentation only. Reuse R003.9 on CPU for near-threshold review decisions. Preserve every raw measurement."""
from pathlib import Path
from passage_records import read_back,digest,report,require_research
from scope41 import ensure,export
from capture43 import token
from copy import deepcopy
from math import isfinite
import json
HERE=Path(__file__).resolve().parent
LABEL='R003.43-review'
def versions():return {f:digest(HERE/f) for f in ('capture43.py','decision43.py','scope41.py')}
def needs_check(cue, corroboration, cut):
    ensure(all(isfinite(x) and 0<=x<=1 for x in (cue,corroboration,cut)),'invalid_confidence')
    return bool(abs(cue-cut)<=.01 or (cue>=cut and abs(corroboration-.5)<=.1))
def flags(w):
    return [w['suggest_replay'],w.get('acoustic_evidence',{}).get('independent_phone_check')]
def review_actions(h,measurements,cpu_measure):
    row=h['measurement'];require_research(row)
    out=dict(version=LABEL,code=versions(),recording_id=h['recording_id'],wave_sha256=row['wave_sha256'],
          device=row['device'],fallbacks=[],changes=[],unresolved=[],whole_score=None,official_score=None)
    if row['device']=='cpu':return out
    ensure(measurements is not None,'missing_capture')
    ensure(set(measurements)=={str(g['index']) for g in row['segments'] if g['research_score'] is not None},'incomplete_measurements')
    for g in row['segments']:
        if g['research_score'] is None:continue
        info=measurements[str(g['index'])];watch=[]
        ensure(g['research_score']==info['local_score'],'different_local_value')
        for w in g['word_evidence']:
            j=w['index']-g['first'];a=info['review'][j];b=info['phone'][j];cut=info['cutoff']
            ensure([a>=cut,b>=.5 if a>=cut else None]==flags(w),'flag_capture_mismatch')
            if needs_check(a,b,cut):watch.append((j,w,a,b))
        if not watch:continue
        checked=cpu_measure(g)
        out['fallbacks'].append(dict(segment_index=g['index'],word_indices=[x[1]['index'] for x in watch],
               source_range_seconds=g['source_range_seconds'],reason=checked['reason']))
        if checked.get('research_score') is None:
            out['unresolved'].append(g['index']);continue
        for j,w,a,b in watch:
            new=checked['word_evidence'][j]
            ensure(new['word']==w['word'] and new['index']==j,'CPU_word_order')
            if flags(w)!=flags(new):
                out['changes'].append(dict(word_index=w['index'],old=flags(w),new=flags(new),
                    gpu_raw=[a,b],thresholds=[cut,.5],reference_evidence=new.get('acoustic_evidence')))
    return out
def apply_view(attempt,record):
    ensure(attempt['recording_id']==record['recording_id'] and attempt['measurement']['wave_sha256']==record['wave_sha256'],'mismatched_attempt')
    v=deepcopy(attempt);r=v['measurement']
    require_research(r)
    words={t['index']:t for g in r['segments'] for t in g['word_evidence']}
    used=set()
    for change in record['changes']:
        k=change['word_index']
        ensure(k in words and k not in used and flags(words[k])==change['old'],'unmatched_review_change')
        w=words[k];used.add(k)
        show,aux=change['new']
        ensure(type(show) is bool and ((show and type(aux) is bool) or (not show and aux is None)),'invalid_reference_flags')
        w['suggest_replay']=show
        if show:
            e=change.get('reference_evidence')
            ensure(e and e['independent_phone_check']==aux,'no_CPU_evidence')
            w['acoustic_evidence']=e|dict(first_phone_peak_s=w['first_peak_s'],last_phone_peak_s=w['last_peak_s'])
        else:w.pop('acoustic_evidence',None)
    if r.get('overview'):
        r['overview']['review_word_count']=sum(w['suggest_replay'] for w in words.values())
    return v
def render_view(view,actions):
    text=report(view)
    notice='**整篇综合分未启用。** 当前提供录音证据与回听，局部片段值不能当作整篇成绩。'
    text=text.replace('**整篇综合分未启用。** 还需要独立的整篇专家评分验证和人工审查。局部提示只用于回听。',notice)
    lines=['',f"回听口径 {LABEL}。提示接近判断阈值时，用同一声学模型在 CPU 复核。"
              f"本次复核 {len(actions['fallbacks'])} 个片段，更新 {len(actions['changes'])} 个词的回听标记。原有测量值与原声保持不变。",'']
    if actions['unresolved']:lines.extend(['部分标记未能复核，跨设备一致性待确认。',''])
    return text.replace(notice,notice+'\n'+'\n'.join(lines),1)
def cpu_oracle(wav,row):
    from article_engine34 import load_file
    from score import Scorer
    from line39 import clean
    x,bad=load_file(wav,maximum=1200.)
    ensure(not bad and digest(wav)==row['wave_sha256'],'mismatched_waveform')
    if row.get('interference_check',{}).get('applied'):
        z=clean(x,'insufficient_level_contrast')
        ensure(z and z[1]['filter']==row['interference_check']['filter'],'correction_mismatch')
        x=z[0]
    ref=None
    def read(g):
        nonlocal ref
        if ref is None:ref=Scorer('cpu')
        txt,lo,hi=token(g)
        return ref.score_signal(x[lo:hi],txt,g['source_range_seconds'][0])
    return read
def write_once(path,text):
    if path.exists():
        ensure(path.is_file() and not path.is_symlink() and path.read_text('utf8')==text,'existing_different_view')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:f.write(text)
def render(path,wav=None):
    p=Path(path).resolve()
    attempt=read_back(p);row=attempt['measurement'];data=None;adc=None
    if row['device']=='cuda':
        f=p.with_name('cue-source.json')
        ensure(f.exists() and not f.is_symlink(),'missing_capture')
        captured=json.loads(f.read_text('utf8'))
        ensure(captured['collector']==versions()['capture43.py'] and captured['original_sha256']==digest(p),'wrong_collector')
        data=captured['data']
        if data:adc=cpu_oracle(wav,row)
    actions=review_actions(attempt,data,adc)
    actions['receipt_sha256']=digest(p)
    projected=apply_view(attempt,actions)
    text=render_view(projected,actions)
    rev=versions()['decision43.py'][:12]
    decision=p.with_name('decisions-'+rev+'.json');out=p.with_name('朗读反馈-'+rev+'.md')
    write_once(decision,json.dumps(actions,ensure_ascii=False,allow_nan=False,indent=1))
    write_once(out,text)
    return dict(feedback=str(out),coverage_report=str(export(p)),decision_path=str(decision),
              reviewed=len(actions['fallbacks']),changes=len(actions['changes']),unresolved=actions['unresolved'],decision_sha256=digest(decision))
def recover_view(path,decision_path):
    p=Path(path).resolve();a=read_back(p)
    d=Path(decision_path).resolve()
    ensure(d.parent==p.parent and d.name=='decisions-'+versions()['decision43.py'][:12]+'.json','wrong_decision_file')
    actions=json.loads(d.read_text('utf8'))
    ensure(actions['receipt_sha256']==digest(p) and actions['code']==versions(),'different_view_protocol')
    return apply_view(a,actions)

