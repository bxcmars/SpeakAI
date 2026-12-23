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

export function scorePanel(id, signal, playClip, chart, correction) {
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
  const tip = el('span', 'r003-tip', '仍缺部分独立验证和人工审查凭据，整篇评分误差未知。开启后本轮计入历史成绩，至少三项有效维度可绘制雷达图。关闭后仅保留学习参考分。');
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
    if (correction) renderCorrection(data);
    status.textContent = data.engine + (data.coverage ? ' · 声学覆盖 ' + data.coverage.join(' / ') + ' 词' : ' · 短句') +
      (data.warnings?.length ? ' · 部分证据有限，请结合原声核对' : '') + (saved ? ' · 已计入历史成绩' : ' · 参考分不计入历史成绩');
  }

  function renderCorrection(data) {
    const cues = Array.isArray(data.replay) ? data.replay.filter(item =>
      item?.word && Array.isArray(item.seconds) && item.seconds.length === 2 &&
      item.seconds.every(Number.isFinite) && item.seconds[0] >= 0 && item.seconds[1] > item.seconds[0]) : [];
    const hint = cues.length ? '建议复听以下词的原声，结合上下文核对发音。'
      : data.replay?.length === 0 ? '在已覆盖的片段中，未发现需要重点复听的词。'
      : '本轮缺少可定位的词级证据，可用下方音素辅助分析。';
    correction.replaceChildren(el('p', 'muted', 'R003 · ' + hint));
    for (const item of cues) {
      const [a,b] = item.seconds;
      const listen = button('复听 ' + item.word + ' · ' + a.toFixed(2) + '–' + b.toFixed(2) + ' 秒', 'play', 'button secondary slim');
      listen.onclick = () => playClip('/api/attempts/' + encodeURIComponent(id) + '/audio#t=' + a + ',' + b, '复听 ' + item.word, item);
      correction.append(listen);
    }
  }

  async function load(official) {
    if (!ready) correction?.replaceChildren(el('p', 'muted', '正在读取 R003 发音证据…'));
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
          ? 'R003 会根据本轮声学证据标出建议复听的词。'
          : 'R003 暂无可复听片段，可用下方音素辅助分析。'));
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
