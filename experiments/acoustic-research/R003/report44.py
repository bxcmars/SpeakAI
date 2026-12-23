"""Local evidence summary. Keep research estimates separate from product feedback and scores."""
from article44 import estimate
from capture44 import HERE,STORE,read,digest,ensure
from pathlib import Path
from passage_records import identity
from math import isfinite
import json
PARAMS=STORE/'bridge.json'
FROZEN='f32803ad74dfa2eea6d97b640c8388a75947e33cd1287a8e112abe96c9a6841c'
def config(p=PARAMS):
    ensure(digest(p)==FROZEN,'transfer_config_changed')
    return read(p)
def code():
    return {k:digest(HERE/k) for k in ('passage44.py','observe44.py','report44.py','article44.py','gap44.py','bridge44.py','capture44.py')}
def validate(z):
    ensure(z['whole_score_enabled'] is False and z['whole_score'] is None and z['official_score'] is None and
           z['article_labels']==0 and z['params_sha256']==FROZEN,'unexpected_official_score_or_config')
    d=z['dimensions'];v=z['experimental_estimate']
    ensure((d is None and v is None) or (d is not None and v is not None and isfinite(v) and 0<=v<=100 and round(d['estimate'],2)==v),
           'estimate_mismatch')
    if z['scope']:
        m=z['scope']
        ensure(m['modeled']+m['missing']+m['unknown']==m['reference'] and m['localized']<=m['modeled'],'word_accounting')
    return z
def make_packet(rec,features,receipt_sha):
    cfg=config();r=rec['measurement']
    z=estimate(r,features,cfg)
    z.update(recording_id=rec['recording_id'],article_version=rec['article_version'],text_sha256=rec['text_sha256'],
        receipt_sha256=receipt_sha,wave_sha256=r['wave_sha256'],params_sha256=FROZEN,software=code(),device=r['device'],
        features_sha256=identity(json.dumps(features,sort_keys=True,allow_nan=False)),reader=r['model'],
        pace=r.get('overview',{}).get('pace',{}),reason=r.get('reason'),independent_passage_acceptance='cancelled_by_user')
    return validate(z)
def compact(z):
    return {k:z[k] for k in ['experimental_estimate','official_score','whole_score','whole_score_enabled','version','estimate_scope',
          'state','scope','warnings','switch_owner','dimensions','params_sha256','independent_passage_acceptance']}
def fmt(x,d=2):
    return f'{x:.{d}f}' if x is not None else '无数据'
def seconds(span):
    return f'{fmt(span[0])} 至 {fmt(span[1])} 秒' if span else '无可靠时间'
def show(z,links):
    validate(z)
    def tag(token):
        return f'[{token}]({links[token]})' if token in links else f'`{token}`'
    lines=['# 整篇朗读研究估分','']
    m=z['scope'];d=z['dimensions'];t=z['time'];v=z['experimental_estimate']
    if d:
        lines.append(f'**研究估分 {v:.2f} / 100**　没有整篇专家分可用于核对准确率。该值只供本机研究，不会写入成绩或雷达。')
    else:
        lines.append('**本次不提供整篇估分。** '+('只在一句中获得局部声学证据。' if 'single_sentence_only' in z['warnings'] else '有效声学证据不足或时间定位不可靠。')+'无返回不计作零分。')
    lines+=['',f"使用 {z['version']} 和冻结短句模型 R003.9。录音标识 `{z['recording_id']}`。"]
    if links.get('feedback'):lines+=['','[逐句反馈与原声回听时间]('+links['feedback']+')']
    if links.get('coverage_report'):lines+=['','[逐句覆盖明细]('+links['coverage_report']+')']
    if links.get('receipt'):lines+=['','[原始测量回执]('+links['receipt']+')']
    if links.get('result'):lines+=['','[估分与每个片段的详细依据]('+links['result']+')']
    if not m:return '\n'.join(lines+['',f"测量状态为 `{z['reason']}`。",''])
    lines+=['','## 覆盖与解释','',
        f"原文 {m['reference']} 词，{m['total_sentences']} 句中有 {m['supported_sentences']} 句得到局部声学证据。"
        f"已建模范围 {m['modeled']} 词，其中 {m['localized']} 词有对应的逐词定位。另有 {m['missing']} 词按疑似整句漏读计入，{m['unknown']} 词证据不足。"]
    if m['internal_alignment_gaps']:lines+=['',f"已建模范围内有 {m['internal_alignment_gaps']} 词未独立定位，片段完整度已包含该范围，不另行扣减。"]
    if d and m['unknown']:
        a,b=d['unknown_scenarios']
        lines+=['',f"**有 {m['unknown']} 个词的证据不足。** 点估计只汇总能判断的部分。如果把无法判断部分分别按全部漏掉和满分读出来估算，结果为 {a:.2f} 至 {b:.2f} 分。此范围只反映这两种假设，不代表统计置信区间。"]
    if d:
        lines+=['','## 分数如何组成','',
           '| 维度 | 估计值 | 计算依据 |','|---|---:|---|',
           f"| 准确度 | {d['accuracy']:.2f} | 声学模型的局部估计、词和音素预测 |",
           f"| 完整度 | {d['completion']:.2f}% | 声学覆盖与有证据的疑似漏句，约 {d['effective_words']:.2f} 个有效词 |",
           f"| 流利度 | {d['fluency']:.2f} | 加入跨句停顿和重读耗时前为 {d['unadjusted_fluency']:.2f} |",
           f"| 韵律 | {d['prosody']:.2f} | 按预计发音词量汇总局部韵律预测 |",
           '', '估分采用准确度 × 完整比例 × 80% + 流利度 × 10% + 韵律 × 10%。权重来自已有短句人评。整篇汇总、停顿与重复的处理为迁移假设。']
    e=z['evidence'] or {};pace=z['pace']
    lines+=['','## 节奏与连贯性','',
        f"检测到发声 {fmt(t['voiced_s'])} 秒，超过开发样本常见范围的跨句与跨段停顿合计 {fmt(t['excess_s'])} 秒，"
        f"疑似重复或纠正中获得声学时间支持的部分共 {fmt(t['retried_s'])} 秒。已去除重叠时间。",'',
        f"参考语速约 {fmt(pace.get('words_per_minute'),1)} 词/分钟，元音间隔 nPVI 为 {fmt(e.get('vowel_npvi'))}，"
        f"音高跨度 {fmt(e.get('pitch_span_st'))} 个半音。语速、节奏和音高供复听，不按快慢或高低直接加减分。"]
    if z['omissions']:
        lines+=['','## 疑似漏读','']
        for g in z['omissions']:
            label='、'.join(map(str,g['sentences']))
            cause='对应音素稀少，按疑似漏读计入。' if g['counted'] else '音素或录音时间证据不足，保留为未决。'
            if g['source']=='acoustic_gap':
                h=g['temporal_support'];cause=f"声学锚点之间最多 {h['frame_upper_bound']} 帧，少于 {h['expected_phones']} 个预期音素。计为疑似漏读，请优先回听。"
            lines.append(f"- 第 {label} 句有 {g['words']} 词。{cause}回听 {seconds(g['replay_seconds'])}，{tag(g['id'])}。")
    if t['pauses'] or t['retries']:
        lines+=['','## 停顿、重复与纠正的回听位置','']
        for a in t['pauses']:
            lines.append(f"- 第 {a['previous']} 句后超出参考时长 {a['excess_s']:.2f} 秒。回听 {seconds(a['replay_seconds'])}，{tag(a['id'])}。")
        for a in t['retries']:
            k='重复' if a['kind']=='possible_repetition' else '自我纠正'
            cue='有对应声学时间。' if a['range_s'] else '声学定位不足，未计入时长。'
            lines.append(f"- 疑似{k}。{cue}回听 {seconds(a['replay_seconds'])}，{tag(a['id'])}。")
    lines+=['','请结合原录音判断。自动提示可能受口音、背景声、转写和边界误差影响。两次估分之差不能单独证明学习进步。','']
    return '\n'.join(lines)
