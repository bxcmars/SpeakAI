import { scorePanel } from './r003.mjs';
import { analyzePronunciation, getPronunciation } from './api.mjs';
import { phoneLesson } from './practice.mjs';
import { button, el, panel } from './ui.mjs';

const svgPart = (tag, attributes) => {
  const item = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, value);
  return item;
};

function abilityChart(metrics, names) {
  const graph = svgPart('svg', { viewBox: '0 0 320 230', role: 'img', 'aria-label': '本次录音的发音分数雷达图，具体分值见下方' });
  graph.classList.add('radar-chart');
  const coordinates = (index, level) => {
    const angle = index * Math.PI * 2 / metrics.length - Math.PI / 2;
    return [160 + Math.cos(angle) * 77 * level, 112 + Math.sin(angle) * 77 * level];
  };
  const polygon = (levels, classes) => svgPart('polygon', {
    points: metrics.map((_, index) => coordinates(index, levels[index]).join(',')).join(' '),
    class: classes,
  });
  for (const level of [.25, .5, .75, 1]) graph.append(polygon(metrics.map(() => level), 'graph-grid'));
  metrics.forEach(([key], index) => {
    const [x, y] = coordinates(index, 1);
    graph.append(svgPart('line', { x1: 160, y1: 112, x2: x, y2: y, class: 'graph-grid' }));
    const [tx, ty] = coordinates(index, 1.24);
    const text = svgPart('text', { x: tx, y: ty + 5, 'text-anchor': 'middle' });
    text.textContent = names[key];
    graph.append(text);
  });
  graph.append(polygon(metrics.map(([, value]) => value / 100), 'radar-data'));
  return graph;
}

function renderMeasurements(container, report) {
  const measurements = [];
  const { recognized_words: words, duration_seconds: duration, pause_analysis: pauses } = report;
  if (Array.isArray(words) && Number.isFinite(duration) && duration > 0) {
    const wordRate = 60 * words.length / duration;
    if (Number.isFinite(wordRate)) measurements.push('识别词速 ' + wordRate.toFixed(1) + ' 词/分钟');
  }
  if (pauses?.status === 'measured' && Array.isArray(pauses.pauses)) {
    const seconds = pauses.pauses.map(pause => pause?.duration_seconds);
    if (seconds.every(value => Number.isFinite(value) && value >= 0)) {
      const total = seconds.reduce((sum, value) => sum + value, 0);
      if (Number.isFinite(total)) measurements.push('停顿总时长 ' + total.toFixed(2) + ' 秒');
    }
  }
  if (measurements.length) container.append(el('p', 'muted', measurements.join(' · ')));
}

export function acousticPanel(report, playClip, {coach} = {}) {
  const section = panel('发音表现', 'volume');
  section.classList.add('acoustic-panel');
  const message = el('p', 'muted', '正在读取已保存的分析…');
  message.setAttribute('role', 'status');
  const resultBody = el('div', 'acoustic-results');
  const run = button('HuBERT 辅助分析音素', 'volume', 'button secondary slim');
  run.disabled = true;
  const lessons = el('a', 'button secondary slim', '查看音素示范与易混音');
  lessons.href = '#phonemes';
  const lifecycle = new AbortController();
  const correction = el('div', 'r003-correction');
  correction.setAttribute('aria-live', 'polite');
  section.append(scorePanel(report.attempt_id, lifecycle.signal, playClip, abilityChart, correction),
    el('h3', 'correction-title', '发音纠正'), correction, run, message, resultBody, lessons);
  let result;
  let shown = 12;

  function draw() {
    resultBody.replaceChildren();
    if (!result || result.status === 'not_analyzed') {
      message.hidden = true;
      return;
    }
    message.hidden = false;
    message.textContent = result.phones?.length ? '展开音素并回听原声。'
      : 'HuBERT · ' + (result.message || '本轮未取得可回听的音素。');
    renderMeasurements(resultBody, report);
    const coverage = result.coverage;
    if (coverage?.target_words) {
      resultBody.append(el('p', 'muted', '有音素证据 ' + coverage.words_with_evidence + ' / ' + coverage.target_words + ' 词'));
    }
    if (!result.phones?.length) return;
    const details = el('details', 'acoustic-details');
    details.append(el('summary', '', '对照原声与示范 · 可回听的音素（' + result.phones.length + '）'));
    for (const phone of result.phones.slice(0, shown)) {
      const item = el('div', 'finding');
      const target = phoneLesson(phone.expected_phone);
      const expected = target ? ' · 目标 /' + target.ipa + '/' : phone.expected_phone ? ' · 目标编码 ' + phone.expected_phone : '';
      item.append(el('strong', '', (phone.word ?? '') + expected));
      const candidate = phoneLesson(phone.observed_phone);
      const observed = candidate ? '声学候选（需核听） /' + candidate.ipa + '/ · ' : '';
      item.append(el('p', '', observed + Number(phone.start_seconds).toFixed(2) + '–' + Number(phone.end_seconds).toFixed(2) + ' 秒'));
      if (phone.audio_url) {
        const replay = button('回听音素', 'play', 'button secondary slim');
        replay.addEventListener('click', () => playClip(phone.audio_url, '回听 ' + (phone.word ?? '') + ' 的音素', phone));
        item.append(replay);
      }
      coach?.(item, phone);
      details.append(item);
    }
    if (shown < result.phones.length) {
      const more = button('查看更多音素', 'chevron', 'button secondary slim');
      more.addEventListener('click', () => { shown += 12; draw(); resultBody.querySelector('details').open = true; });
      details.append(more);
    }
    resultBody.append(details);
  }

  async function load(active) {
    run.disabled = true;
    message.hidden = false;
    if (active) message.textContent = '正在分析本机录音…';
    try {
      result = await (active ? analyzePronunciation : getPronunciation)(report.attempt_id, lifecycle.signal);
      if (!lifecycle.signal.aborted) draw();
    } catch (error) {
      if (!lifecycle.signal.aborted) message.textContent = '发音分析暂不可用。' + error.message;
    } finally {
      if (!lifecycle.signal.aborted) run.disabled = false;
    }
  }

  run.addEventListener('click', () => load(true));
  load(false);
  return { section, close: () => { lifecycle.abort(); } };
}
