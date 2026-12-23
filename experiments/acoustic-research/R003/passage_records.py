"""Private, append-only reading attempts, summaries and replay. No copying into the product."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,uuid,wave,math,re,html,os
BASE=Path(__file__).resolve().parent/'passage34'
RUNS=BASE/'runs'
def identity(data):
    return hashlib.sha256(data.encode('utf8') if isinstance(data,str) else data).hexdigest()
def digest(file):
    with Path(file).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def pcm_id(path):
    h=hashlib.sha256()
    try:
        with wave.open(str(path),'rb') as wav:
            h.update(str((wav.getframerate(),wav.getsampwidth(),wav.getnchannels())).encode('ascii'))
            while buf:=wav.readframes(65536):h.update(buf)
        return h.hexdigest()
    except (wave.Error,EOFError,OSError):return None
def require_research(r):
    if any(r.get(k) is not None for k in ('official_score','whole_score','research_score')):
        raise ValueError('article_grade_locked')
    if r.get('scope')!='whole_reading':raise ValueError('wrong_scope')
    for p in r.get('document',{}).get('paragraphs',[])+r.get('sentences',[]):
        if p.get('official_score') is not None or p.get('research_score') is not None:raise ValueError('nonlocal_grade_locked')
    for p in r.get('segments',[]):
        if p['official_score'] is not None:raise ValueError('official_score_locked')
def snapshot(row,text,version=None,prior=None):
    require_research(row)
    h=identity(text);doc=row.get('document',{})
    if doc and doc.get('text_sha256')!=h:raise ValueError('reference_digest_mismatch')
    if not row.get('wave_sha256'):raise ValueError('missing_wave_digest')
    ver=version or h[:16]
    if not isinstance(ver,str) or len(ver)>100 or not ver.strip() or any(ord(c)<32 for c in ver):raise ValueError('invalid_article_version')
    if prior is not None and (prior['article_version']!=ver or prior['text_sha256']!=h):
        raise ValueError('cannot_link_different_reference')
    key=uuid.uuid4().hex
    r=dict(recording_id=key,first_recording_id=key if prior is None else prior['first_recording_id'],
        previous_recording_id=prior['recording_id'] if prior is not None else None,article_version=ver,text_sha256=h,
        created_utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),measurement=row)
    if prior:r['comparison_to_previous']=comparison(prior,r)
    return r
def comparison(a,b):
    if a['text_sha256']!=b['text_sha256'] or a['article_version']!=b['article_version']:raise ValueError('different_reference')
    x=a['measurement'];y=b['measurement']
    require_research(x);require_research(y)
    same=x['wave_sha256']==y['wave_sha256'] or bool(x.get('pcm_sha256') and x.get('pcm_sha256')==y.get('pcm_sha256'))
    engine=all(x.get(k)==y.get(k) for k in ['model','code','recognizer_inventory','acoustic_inventory','pause_measurement_version'])
    change={}
    if engine:
        for name,key in [('active_span_seconds','pace'),('words_per_minute','pace'),('pause_share','pace'),('span_st','prosody')]:
            u=x.get('overview',{}).get(key,{}).get(name)
            v=y.get('overview',{}).get(key,{}).get(name)
            if u is not None and v is not None:change[name]=round(v-u,4)
    return dict(kind='same_audio' if same else 'separate_files_without_progress_labels',same_measurement_version=engine,
        descriptive_change=change,verified_progress=None,official_grade_change=None)
def store(r,root=RUNS):
    require_research(r['measurement']);key=r['recording_id']
    if not re.fullmatch(r'[a-f0-9]{32}',key):raise ValueError('invalid_attempt_id')
    if BASE.resolve() not in Path(root).resolve().parents:raise ValueError('outside_research_directory')
    folder=Path(root)/key
    contents=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False).encode('utf8')
    printable=report(r)
    folder.mkdir(exist_ok=False,parents=True)
    path=folder/'receipt.json'
    with path.open('xb') as f:f.write(contents)
    with (folder/'receipt.sha256').open('x',encoding='ascii') as f:f.write(identity(contents)+'\n')
    with (folder/'回听记录.md').open('x',encoding='utf8',newline='\n') as f:f.write(printable)
    return path
def read_back(path):
    path=Path(path).resolve()
    if BASE.resolve() not in path.parents or path.name!='receipt.json':raise ValueError('outside_attempt_folder')
    if digest(path)!=path.with_suffix('.sha256').read_text('ascii').strip():raise ValueError('receipt_digest_mismatch')
    r=json.loads(path.read_text('utf8'))
    if r['recording_id']!=path.parent.name:raise ValueError('attempt_id_mismatch')
    require_research(r['measurement'])
    return r
def word_window(row,index):
    for g in row['segments']:
        for w in g['word_evidence']:
            if w['index']==index:
                a,b=w['replay_seconds'];d=row['audio']['seconds']
                return [round(max(0.,a-.12),4),round(min(d,b+.12),4)]
    return None
def find_window(row,tag):
    if not re.fullmatch('[a-z-]+[0-9]+',tag):raise ValueError('invalid_clip_name')
    for e in row.get('content',{}).get('events',[]):
        if e['id']==tag:return e['replay_seconds']
    for p in row.get('pauses',[])+row.get('speech_breaks',[]):
        if p['id']==tag:return p['replay_seconds']
    m=re.fullmatch('(word|transition|sentence|fragment)-([1-9][0-9]{0,5})',tag)
    if not m:return None
    name=m[1];i=int(m[2])-1
    if name=='word':return word_window(row,i)
    key={'transition':'transitions','sentence':'sentences','fragment':'segments'}[name]
    if i>=len(row[key]):return None
    item=row[key][i]
    return item.get('replay_seconds') or item.get('source_range_seconds') or item.get('review_only_seconds')
def replay(path,wav,tag):
    source=Path(path).resolve()
    row=read_back(source)['measurement']
    if digest(wav)!=row['wave_sha256']:raise ValueError('different_audio')
    win=find_window(row,tag)
    if not win:raise ValueError('no_attested_window')
    with wave.open(str(wav),'rb') as f:
        rate=f.getframerate();n=f.getnframes()
        a,b=win
        if not (0<=a<b<=n/rate+.001):raise ValueError('clip_outside_wave')
        low=max(0,round(a*rate));hi=min(n,round(b*rate))
        f.setpos(low);buf=f.readframes(hi-low)
        params=(f.getnchannels(),f.getsampwidth(),rate,0,'NONE','not compressed')
        if not buf or len(buf)!=(hi-low)*params[0]*params[1]:raise ValueError('incomplete_wave')
    folder=source.parent/'回听'
    if source.parent not in folder.resolve().parents:raise ValueError('invalid_clip_path')
    folder.mkdir(exist_ok=True)
    dest=folder/(tag+'.wav')
    if dest.exists():
        if dest.is_symlink() or dest.resolve().parent!=folder.resolve():raise ValueError('invalid_clip_path')
        with wave.open(str(dest),'rb') as f:
            if f.getparams()[:3]!=params[:3] or f.readframes(f.getnframes())!=buf:raise ValueError('changed_existing_clip')
    else:
        with dest.open('xb') as f:
            with wave.open(f,'wb') as w:w.setparams(params);w.writeframes(buf)
    return dest
def clean(x):
    return html.escape(str(x),quote=False).replace('|','&#124;').replace('\n',' ').replace('\r',' ').replace('[','&#91;').replace(']','&#93;').replace('](','&#93;(').replace('\x60','&#96;')
def fmt(n,d=2):
    return '—' if n is None else f'{n:.{d}f}'
def interval(seq):
    return '无独立片段' if not seq else f'{seq[0]:.2f}–{seq[1]:.2f} 秒'
TAGS={'possible_omission':'疑似漏词','possible_substitution':'疑似换词','possible_repetition':'疑似重复',
    'possible_self_correction':'疑似改口','possible_addition':'疑似增读','possible_sentence_skip':'疑似跳句',
    'possible_paragraph_skip':'疑似跳段'}
def message(reason):
    return {'silence':'音量太低或静音','insufficient_speech':'发声不足','clipping':'录音削波','attenuated_clipping':'波形疑似削波',
       'missing_transcript':'没有可用转写','reference_not_supported':'原文与录音无法可靠对应','invalid_wav':'无法读取 WAV',
       'insufficient_level_contrast':'背景与发声区分不足','unknown_pronunciation_in_dictionary':'词典缺少对应读音',
       'no_corresponding_speech':'未定位到对应朗读','no_reliable_anchor':'缺少可靠定位词','no_supported_fragment':'片段声学证据不足',
       'coverage_requires_review':'覆盖不足，建议回听','review_reading_against_reference':'请核对原文和录音',
       'insufficient_reference_anchors':'片段定位词不足','fragment_incomplete':'片段未完整对应','fragment_duration':'局部时长超出范围',
       'requires_one_sentence_3_to_10_words':'片段不在 3 至 10 词范围','use_english_words_spell_out_digits':'数字或词形需要核对'
       }.get(reason,reason or '—')
def report(r):
    z=r['measurement']
    require_research(z)
    parts=['# 英语朗读回听记录','',
        '**整篇综合分未启用。** 还需要独立的整篇专家评分验证和人工审查。局部提示只用于回听。','',
        f"文章版本 {clean(r['article_version'])}　·　录音 {r['recording_id']}　·　{clean(z['model'])}",'']
    if r.get('previous_recording_id'):
        previous=r['previous_recording_id']
        m=r['comparison_to_previous']
        parts.extend([f"本次重读关联首读 {r['first_recording_id']}，上一轮是 {previous}。",''])
        if m['kind']=='same_audio':parts.extend(['和上次使用相同音频，仅供复测。',''])
        elif m['same_measurement_version'] and m['descriptive_change']:
            diff=m['descriptive_change']
            parts.extend([f"相对上一轮，语速变化 {fmt(diff.get('words_per_minute'),1)} 词/分钟，发声跨度变化 {fmt(diff.get('active_span_seconds'))} 秒。仅描述录音差异，不能据此认定进步。",''])
        else:parts.extend(['两次测量缺少可比信息，不给出变化方向。',''])
    fix=z.get('interference_check')
    if fix and fix.get('applied'):
        what=f"{fix['line_hz']} Hz 的持续嗡声" if fix.get('line_hz') else '直流偏移'
        if fix.get('line_hz') and fix.get('dc'):what+='及直流偏移'
        parts.extend([f"**录音处理说明**　原录音的发声与背景区分不足。分析时在内存里去除了{what}，并重新检查了录音。下面的局部研究值基于处理后的信号，回听片段始终取自原录音。",''])
    if not z.get('overview'):
        parts.extend(['## 录音检查','',f"本次未能形成可靠的整篇记录。{clean(message(z.get('reason')))}。",''])
        return '\n'.join(parts)
    d=z['document'];f=z['overview'];pace=f['pace'];pit=f['prosody']
    parts.extend(['## 本次覆盖','',
        f"录音 {fmt(z['audio']['seconds'])} 秒，定位到 {f['located_sentences']}/{f['expected_sentences']} 句。原文 {f['reference_words']} 词，{f['acoustic_words']} 词有可用的局部声学证据。未定位词也在分母中。",'',
        f"转写估算约 {fmt(pace['words_per_minute'],1)} 词/分钟，扣除至少 0.25 秒的内部低能量区间后约 {fmt(pace['excluding_pause_wpm'],1)} 词/分钟。内部低能量区间共 {fmt(pace['internal_pause_seconds'])} 秒。",'',
        f"有声部分基频中位数 {fmt(pit['median_hz'],1)} Hz，中间 80% 的音高跨度约 {fmt(pit['span_st'])} 个半音。音高、语速和停顿只作描述。",''])
    gaps=f.get('speech_breaks')
    if gaps is not None:
        parts.extend([f"发声检测找到 {gaps['count']} 处至少 0.25 秒的停顿，共 {fmt(gaps['seconds'],3)} 秒。已关联到句间或段间的有 {gaps['linked']} 处。背景声存在时，停顿区间与低能量区间会有差别。",''])
    issues=z['content']['events']
    parts.extend(['## 先听这些位置',''])
    if issues:
        parts.extend(['| 回听编号 | 位置 | 提示 | 原文 | 听辨线索 | 回听范围 |','|---|---|---|---|---|---|'])
        for e in issues:
            name=TAGS.get(e['kind'],e['kind'])
            if e.get('review')=='conflicting_evidence':name+='，音素与转写不一致'
            ref=' '.join(e.get('reference',[]))
            obs=' '.join(e.get('heard',[]))
            if e.get('source')=='phone_sequence_only':obs='音素序列出现两次'
            if e.get('source')=='repeated_phone_prefix':obs='起读音相同，后续发音不同'
            if len(ref)>66:ref=ref[:63]+'…'
            parts.append(f"| {e['id']} | 第{e['paragraph']+1}段，全文第{e['sentence']+1}句 | {name} | {clean(ref or '—')} | {clean(obs or '—')} | {interval(e['replay_seconds'])} |")
        parts.extend(['','句序和词序均从全文开头按 1 起算。漏读位置播放相邻上下文。转写可能遗漏或混淆声音，回听提示需要核实。',''])
    else:parts.extend(['未发现明确的文字错位提示。仍可回听下方声学片段。',''])
    for v in z.get('spoken_forms',[]):
        parts.extend([f"原转写 {clean(' '.join(v['original']))}，按原文词形 {clean(' '.join(v['aligned']))} 对齐，位于 {interval(v['range_seconds'])}。",''])
    if any(h.get('method')=='unique_context' for h in z.get('spoken_forms',[])):
        parts.extend(['缩写按上下文对齐，拆分词的时间由同一段读音估算，不能证明两个词分别完整发音。',''])
    if z.get('independent_skip_cues'):
        parts.extend(['## 跳读复核',''])
        for c in z['independent_skip_cues']:
            line={'phones_sparse':'音素模型也很少找到对应的声音，请回听跳读前后两侧。',
                  'conflicting_phones':'音素模型找到了部分对应发音，和转写判断有出入，请先核对原声。',
                  'unresolved':'音素证据不足以判断此处是否跳读。'}[c['cue']]
            parts.extend([f"**{c['id']}**　{line}",''])
        parts.extend(['复核时只比较原文读音和录音里的音素顺序，不使用转写文字。口音、语速和重复也可能影响结果。',''])
    parts.extend(['## 逐句节奏','',
        '| 全文句序 | 原文 | 录音范围 | 有证据词数 | 词/分钟 | 句尾变化（半音） |',
        '|---|---|---|---:|---:|---:|'])
    for q in z['sentences']:
        i=q['index'];s=d['sentences'][i]
        mark=interval(q['source_range_seconds']) if q['source_range_seconds'] else message(q.get('reason'))
        if q.get('review_only_seconds'):mark='仅供回听 '+interval(q['review_only_seconds'])
        parts.append(f"| sentence-{i+1} | {clean(s['text'])} | {mark} | {q['acoustic_words']}/{s['stop']-s['first']} | {fmt(q.get('pace',{}).get('words_per_minute'),1)} | {fmt(q.get('prosody',{}).get('ending_change_st'))} |")
    if z.get('review_only_sentences'):
        parts.extend(['','有些句子的转写缺少可靠定位词。标为“仅供回听”的范围由音素和转写时间共同估计，不计入已定位句数、声学覆盖或成绩。'])
    if z.get('boundary_adjustments'):
        parts.extend(['','个别词的末音与下一词起音之间有明确停顿。已按停顿两侧的音素峰值复核切分点，原始时间保留在回执中。'])
    if z['transitions']:
        parts.extend(['','## 跨句衔接','','| 回听编号 | 句间位置 | 发声停顿（秒） | 低能量时长（秒） | 起读音高变化（半音） | 回听范围 |','|---|---|---:|---:|---:|---|'])
        for k,q in enumerate(z['transitions'],1):
            kind={'skip_context':'跨越未定位内容','paragraph':'段间','sentence':'句间'}[q['kind']]
            parts.append(f"| transition-{k} | {q['previous']+1} → {q['following']+1}，{kind} | {fmt(q.get('speech_break_seconds'),3)} | {fmt(q['quiet_seconds'])} | {fmt(q['pitch_reset_st'])} | {interval(q['replay_seconds'])} |")
        parts.extend(['','发声停顿按语音活动定位，破折号表示没有可靠关联到至少 0.25 秒的停顿。低能量时长取两侧发音锚点间最长的连续低能量区间，0 表示没有测到至少 0.12 秒的安静区间。'])
    patched=[str(i+1) for i,e in enumerate(z.get('transitions',[])) if e.get('original')]
    if patched:
        parts.extend(['','第 '+'、'.join(patched)+' 处衔接缺少稳定的转写时间。此处使用相邻片段的音素峰值和原波形复测，原时间仍保留在回执中。'])
    unlinked=[g for g in z.get('speech_breaks',[]) if g['transition'] is None and g['seconds']>=.60]
    if unlinked:
        parts.extend(['','## 句内或尚未归属的较长停顿','','| 回听编号 | 未检测到语音的区间 | 持续秒数 | 回听范围 |','|---|---|---:|---|'])
        for gap in unlinked:parts.append(f"| {gap['id']} | {interval(gap['range_seconds'])} | {fmt(gap['seconds'],3)} | {interval(gap['replay_seconds'])} |")
        parts.extend(['','此表列出至少 0.60 秒的停顿。换气、低音量和背景声也可能产生提示。'])
    cues=[w for g in z['segments'] for w in g['word_evidence'] if w['suggest_replay']]
    if cues:
        parts.extend(['','## 建议复听的词','','| 回听编号 | 原文词 | 首末音素峰值 | 含上下文的回听范围 |','|---|---|---|---|'])
        for w in cues:
            parts.append(f"| word-{w['index']+1} | {clean(w['word'])} | {interval([w['first_peak_s'],w['last_peak_s']])} | {interval(word_window(z,w['index']))} |")
        parts.extend(['','这些位置有值得复听的声学表现，不直接判定为错音。'])
    parts.extend(['','## 局部声学研究值','',
        '每个数值只对应所列片段，长句可拆成多段。尚未验证整篇量表，片段值不进入正式成绩或历史成绩。','',
        '| 回听编号 | 原文片段 | 范围 | 有声学证据词数 | 局部研究值或原因 |','|---|---|---|---:|---|'])
    for g in z['segments']:
        v=fmt(g['research_score']) if g['research_score'] is not None else message(g['reason'])
        parts.append(f"| fragment-{g['index']+1} | {clean(g['reference'])} | {interval(g['source_range_seconds'])} | {len(g['word_evidence'])}/{g['stop']-g['first']} | {clean(v)} |")
    parts.extend(['',f"声学模型 {z['acoustic_version']}，原文哈希 {r['text_sha256'][:16]}，音频哈希 {z['wave_sha256'][:16]}。",''])
    return '\n'.join(parts)
