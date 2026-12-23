"""Audit scope of observed speech separately from gaps. No selection by target or local grade."""
from collections import Counter
from pathlib import Path
import sys,json
from passage_records import read_back, require_research, digest
def ensure(value,why):
    if not value:raise ValueError(why)
def scope(row):
    require_research(row)
    doc=row.get('document',{})
    n=len(doc.get('words',[]));ns=len(doc.get('sentences',[]))
    z=dict(reference=n,acoustic=0,sentence_count=ns,sentence_local=0,
           no_reference_alignment=0,observed_without_evidence=0,unassessable=0,
           unmeasured_by_reason={},unlocated_sentences=[],review_only_sentences=[],per_sentence=[],
           retry_cues=0,matched_with_support=0,substitution_with_support=0,
           article_grade_enabled=False,whole_score=None,warnings=[])
    if not row.get('overview'):
        z.update(unassessable=n,warnings=[row.get('reason') or 'no_article_evidence'])
        return z
    o=row['overview'];links=row['content']['links'];ss=row['sentences']
    ensure(n>0 and n==len(links)==o['reference_words'] and len(ss)==ns,'different_text_size')
    eligible={};segments={}
    for g in row['segments']:
        lo,hi=g['first'],g['stop']
        ensure(0<=lo<hi<=n,'invalid_segment')
        for k in range(lo,hi):
            ensure(k not in segments,'overlapping_segments')
            segments[k]=g
        for word in g['word_evidence']:
            k=word['index']
            ensure(k not in eligible and lo<=k<hi and g['research_score'] is not None,'duplicate_or_unscored')
            ensure(links[k]['observed'] is not None and links[k]['mode'] in ('matched','substituted')
                   and links[k]['observed']==word['observed_index'] and links[k]['mode']==word['content_mode'],
                   'unsupported_word')
            eligible[k]=word
    reasons=Counter();end=0
    for i,s in enumerate(ss,1):
        a,b=s['first'],s['stop']
        ensure(a==end and s['index']==i-1 and b>a and b<=n,'sentence_order')
        end=b
        local=0;gaps=0;loss=Counter()
        for k in range(a,b):
            link=links[k]
            ensure(link['reference']==k and (link['observed'] is None)==(link['mode']=='omitted'),'reference_changed')
            if k in eligible:
                local+=1
                z['matched_with_support' if link['mode']=='matched' else 'substitution_with_support']+=1
            elif link['observed'] is None:gaps+=1
            else:
                cause=segments[k].get('reason') if k in segments else s.get('reason')
                loss[cause or 'no_acoustic_evidence']+=1
        ensure(local==s['acoustic_words'] and local+gaps+sum(loss.values())==b-a,'inconsistent_sentence')
        if s['source_range_seconds'] is None:
            ensure(not local,'credit_on_unlocated_sentence')
            z['unlocated_sentences'].append(i)
        if s.get('review_only_seconds'):
            ensure(not local and s['source_range_seconds'] is None,'review_only_credit')
            z['review_only_sentences'].append(i)
        z['per_sentence'].append(dict(sentence=i,reference=b-a,acoustic=local,no_reference_alignment=gaps,
                  observed_without_evidence=sum(loss.values()),unmeasured_by_reason=dict(loss)))
        z['acoustic']+=local;z['no_reference_alignment']+=gaps
        z['observed_without_evidence']+=sum(loss.values());reasons.update(loss)
        z['sentence_local']+=int(local>0)
    ensure(end==n and z['acoustic']==o['acoustic_words']==len(eligible)
       and z['no_reference_alignment']==o['unlocated_words'] and len(z['unlocated_sentences'])==ns-o['located_sentences'],
       'totals_disagree')
    z['unmeasured_by_reason']=dict(reasons)
    z['retry_cues']=sum(e['kind'] in ('possible_repetition','possible_self_correction') for e in row['content']['events'])
    # Flags for human-readable availability and for diagnostic stratification only.
    # Never remove a low score, or count a missing word as a technical no-return.
    if not eligible:z['warnings'].append('no_acoustic_evidence')
    elif z['sentence_local']==1 and ns>1:z['warnings'].append('single_sentence_only')
    if z['observed_without_evidence']>z['acoustic']:z['warnings'].append('mostly_unmeasured')
    status=row.get('phonetic_coverage',{}).get('status')
    if status!='measured':z['warnings'].append(status or 'no_global_phone_path')
    return z
REASONS=dict(single_sentence_only='只有一句有局部证据',mostly_unmeasured='超过一半有对应声音的词缺少局部声学证据',
    unreliable_speech_spectrum='频谱不足以可靠测量',insufficient_level_contrast='声音强弱区分不足',
    no_reliable_anchor='缺少可靠的原文定位',no_acoustic_evidence='缺少声学证据',
    reference_not_supported='录音与提供的原文无法可靠对应',silence='静音',invalid_wav='无法读取录音',
    insufficient_reference_anchors='缺少原文锚点',possible_incomplete_reading='可能没有读完',
    review_reading_against_reference='需核对原文与实际读法',sequence_too_long='整篇音素序列超出计算范围')
def render(z):
    def labels(x):return '、'.join(REASONS.get(k,k) for k in x)
    msg=['# 整篇声学证据范围','',f"原文有 {z['reference']} 词，得到局部声学证据的有 {z['acoustic']} / {z['reference']} 词。"
         f"有局部证据的句子共 {z['sentence_local']} / {z['sentence_count']} 句。整篇综合分未启用。",'']
    if z['warnings']:msg+=['**不能用已测片段代表整篇。** '+labels(z['warnings'])+'。','']
    if z['unassessable']:msg+=['录音未通过检查，无法据此判断哪些词漏读。','']
    else:
        msg+=[f"有对应声音但无局部声学证据的词共 {z['observed_without_evidence']} 个。"
              f"原文中另有 {z['no_reference_alignment']} 个词没有对齐到声音，需结合上下文核对。"
              f"已测词中有 {z['substitution_with_support']} 个可能发生替换。是否有证据与读音是否正确是两个判断。",'']
        if z['review_only_sentences']:
            msg+=['第 '+'、'.join(map(str,z['review_only_sentences']))+' 句只保留估计回听范围，计数时没有把它算成已定位。','']
        msg+=['| 句子序号 | 原文词数 | 已测词 | 未对齐 | 对应声音未测 | 未测原因 |','|---:|---:|---:|---:|---:|---|']
        for x in z['per_sentence']:
            reason='、'.join(f"{REASONS.get(k,k)} {v} 词" for k,v in x['unmeasured_by_reason'].items()) or '—'
            msg+=[f"| {x['sentence']} | {x['reference']} | {x['acoustic']} | {x['no_reference_alignment']} | {x['observed_without_evidence']} | {reason} |"]
    return '\n'.join(msg)+'\n'
def export(path):
    receipt=read_back(path)
    z=scope(receipt['measurement']);text=render(z)
    p=Path(path).resolve().with_name('声学覆盖-'+digest(Path(__file__))[:10]+'.md')
    if p.exists():
        ensure(p.is_file() and not p.is_symlink() and p.read_text('utf8')==text,'different_existing_report')
    else:
        with p.open('x',encoding='utf8',newline='\n') as f:f.write(text)
    return p
if __name__=='__main__':print(export(sys.argv[1]))
