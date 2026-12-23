import { r003Score } from './api.mjs';
import { button, el } from './ui.mjs';

const messages = {
  missing_model: '本机缺少 R003 模型或运行环境。',
  missing_audio: '找不到本轮录音。',
  busy: '另一轮录音正在评测，请稍后重试。',
  withheld: '本轮声学证据不足，未出分。请核对原文、音量和录音完整性。',
  failed: '本机评测未完成，请检查模型资源后重试。'
};

export const axisNames = {accuracy:'准确度', completion:'完整度', fluency:'流利度', prosody:'韵律'};

const exercises = {
  accuracy: '选一句慢速跟读，对照示范听清每个词的起音和收尾，再按原速读一遍。',
  completion: '边看原文边回听，核对短词和句尾是否读全，再把整句连起来读。',
  fluency: '先按意思把长句分成几小段，每段一口气读完，再连起来读，尽量减少段内停顿。',
  prosody: '先听一句示范，找出重读的词，再模仿轻重变化和句尾的语调。'
};

export function practiceAdvice(axes, data, word) {
  const limited = data.warnings?.length || data.coverage?.[0] < data.coverage?.[1];
  const scope = limited ? '本次仅供局部参考。' : '';
  const ranked = axes.map(([key, value]) => [key, Number(value.toFixed(1))])
    .sort((a, b) => a[1] - b[1]);
  const review = word ? '先对照示范回听「' + word + '」，再把它放回原句跟读一遍。' : '';
  if (ranked.length < 2) return scope + (review ||
    '本轮可比较的分项不足。先听一句示范，跟读后回放原声，对比重音和停顿。');
  const [low, value] = ranked[0];
  const [high, best] = ranked.at(-1);
  if (value === best) return scope + '本轮各项得分相同。' + (review || '选一句跟读，录下第二遍，与首读对比节奏和发音。');
  const focus = ranked.filter(([, score]) => score === value).map(([key]) => axisNames[key]).join('和');
  const summary = axisNames[high] + '得分较高，' + focus + '相对较低。';
  return scope + summary + (low === 'accuracy' && review ? review : exercises[low]);
}

export function scorePanel(id, signal, chart, correction, onEvidence) {
  const box = el('div', 'r003');
  const bar = el('div', 'r003-bar');
  const toggle = el('input');
  toggle.type = 'checkbox';
  toggle.setAttribute('role', 'switch');
  const label = el('label');
  label.append(toggle, el('span', '', '正式评分'));
  const info = el('button', 'r003-info', 'i');
  info.type = 'button';
  info.setAttribute('aria-label', '正式评分说明');
  const explanation = '仍缺部分独立验证和人工审查凭据，整篇评分误差未知。开启后本轮计入历史成绩，至少三项有效维度可绘制雷达图。关闭后仅保留学习参考分。';
  const tip = el('span', 'r003-tip', explanation);
  tip.id = 'r003-tip-' + id;
  tip.setAttribute('role', 'tooltip');
  info.setAttribute('aria-describedby', tip.id);
  info.onclick = () => info.classList.toggle('open');
  info.onblur = () => info.classList.remove('open');
  info.onkeydown = e => { if (e.key === 'Escape') { info.classList.remove('open'); info.blur(); } };
  bar.append(el('strong', '', '声学评分'), label, info, tip);
  const output = el('div', 'r003-output');
  const status = el('p', 'muted');
  status.setAttribute('role', 'status');
  const run = button('获取学习参考分与发音建议', 'volume', 'button secondary slim');
  box.append(bar, output, status, run);
  let saved = false;
  let ready = false;

  function render(data) {
    saved = Number.isFinite(data.official_score);
    ready = true;
    output.replaceChildren(el('strong', '', (saved ? '正式综合分 · ' : '学习参考分 · ') +
      (saved ? data.official_score : data.reference_score).toFixed(2) + ' / 100'));
    const axes = Object.keys(axisNames).map(k => [k, data.dimensions?.[k]])
      .filter(([,v]) => Number.isFinite(v) && v >= 0 && v <= 100);
    if (saved) {
      if (axes.length >= 3) output.append(chart(axes, axisNames));
      else output.append(el('p', 'muted', data.engine === 'R003.9'
        ? '短句模型仅提供综合分，已计入历史成绩。雷达图需要至少三个维度。'
        : '有效维度少于三项，暂不绘制雷达图。'));
    }
    if (data.dimensions) {
      const row = el('div', 'r003-grid');
      for (const [key, title] of Object.entries(axisNames)) {
        const value = data.dimensions[key];
        row.append(el('span', '', title + ' ' + (Number.isFinite(value) ? value.toFixed(1) : '—')));
      }
      output.append(row);
    }
    const word = onEvidence?.(data.replay);
    status.textContent = practiceAdvice(axes, data, word);
    tip.textContent = explanation + ' ' + data.engine +
      (data.coverage ? ' · 声学覆盖 ' + data.coverage.join(' / ') + ' 词' : ' · 短句') +
      (saved ? ' · 已计入历史成绩' : ' · 参考分不计入历史成绩');
  }

  async function load(official) {
    if (!ready) correction?.replaceChildren(el('p', 'muted', '正在读取发音证据…'));
    toggle.disabled = true;
    run.hidden = true;
    status.textContent = official == null ? '正在读取本轮评分…' : ready ? '正在保存…' : '正在本机评测，长文需要更多时间…';
    let waiting = false;
    let idle = false;
    try {
      const data = await r003Score(id, official, signal);
      if (signal.aborted) return;
      idle = data.status === 'idle';
      if (data.status === 'busy') {
        waiting = true;
        status.textContent = '本机评测中，正在等待读取本轮结果…';
        setTimeout(() => { if (!signal.aborted) load(null); }, 2500);
      } else if (data.status === 'ready') render(data);
      else if (data.status === 'idle') status.textContent = data.engine + ' · 按需评测本轮录音';
      else status.textContent = messages[data.status] || messages.failed;
    } catch {
      status.textContent = '无法读取评分状态，请刷新后重试。';
    } finally {
      if (!ready && !waiting) correction?.replaceChildren(el('p', 'muted',
        idle
          ? '点击上方按钮，分析本轮需要练习的单词。'
          : '本轮证据不足，暂时无法定位需要练习的词。'));
      toggle.checked = saved;
      toggle.disabled = waiting;
      run.hidden = ready || waiting;
    }
  }
  toggle.onchange = () => load(toggle.checked);
  run.onclick = () => load(false);
  load(null);
  return box;
}
