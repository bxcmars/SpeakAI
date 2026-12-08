import { analyzePronunciation, getPronunciation } from './api.mjs';
import { button, el, panel } from './ui.mjs';

const labels = {
  pronunciation_accuracy: '发音准确度', overall: '综合得分', vowels: '元音', consonants: '辅音',
  completeness: '完整度', fluency: '流利度', prosody: '韵律', rhythm: '停顿节奏',
};
const scoreMessages = {
  calibration_required: '人工标注的评分校准通过后，这里会显示对应的分数。',
  insufficient_acoustic_coverage: '本次录音中可可靠定位的词或音素较少，暂无法给出分数。',
  invalid_calibration: '本机评分校准文件无法读取。',
  calibration_not_applicable: '本机校准与本次录音的模型设置或证据范围不匹配。',
};

const svgPart = (tag, attributes) => {
  const item = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, value);
  return item;
};

function abilityChart(metrics) {
  const graph = svgPart('svg', { viewBox: '0 0 320 230', role: 'img', 'aria-label': '发音能力雷达图，具体分值见下方' });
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
    text.textContent = labels[key] ?? key;
    graph.append(text);
  });
  graph.append(polygon(metrics.map(([, value]) => value / 100), 'radar-data'));
  return graph;
}

function renderScores(container, result) {
  const scores = result.scores;
  const metrics = [
    ['pronunciation_accuracy', scores?.pronunciation_accuracy], ['overall', scores?.overall],
    ...Object.entries(scores?.dimensions ?? {}),
  ].filter(([, value]) => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 100);
  if (!metrics.length) {
    container.append(el('p', 'muted', scoreMessages[result.score_reason] ?? '本次录音暂无经过校准的发音分数。'));
    return;
  }
  if (metrics.length >= 3) container.append(abilityChart(metrics));
  const list = el('dl', 'score-grid');
  for (const [key, value] of metrics) {
    const cell = el('div', 'score-cell');
    cell.append(el('dt', '', labels[key] ?? key), el('dd', '', value.toFixed(1) + ' / 100'));
    list.append(cell);
  }
  container.append(list);
}

export function acousticPanel(report, playClip) {
  const section = panel('发音分析', 'volume');
  section.classList.add('acoustic-panel');
  const message = el('p', 'muted', '正在读取已保存的分析…');
  message.setAttribute('role', 'status');
  const resultBody = el('div', 'acoustic-results');
  const run = button('分析发音证据', 'volume');
  run.disabled = true;
  section.append(message, run, resultBody);
  const lifecycle = new AbortController();
  let result;
  let shown = 12;

  function draw() {
    resultBody.replaceChildren();
    if (!result || result.status === 'not_analyzed') {
      message.textContent = '分析录音中的音素位置，并回听对应原声。';
      return;
    }
    message.textContent = result.message || (result.phones?.length ? '展开音素并回听原声。' : '本次录音未取得可靠声学证据。');
    renderScores(resultBody, result);
    const coverage = result.coverage;
    if (coverage?.target_words) {
      resultBody.append(el('p', 'muted', '有音素证据 ' + coverage.words_with_evidence + ' / ' + coverage.target_words + ' 词'));
    }
    if (!result.phones?.length) return;
    const details = el('details', 'acoustic-details');
    details.append(el('summary', '', '可回听的音素（' + result.phones.length + '）'));
    for (const phone of result.phones.slice(0, shown)) {
      const item = el('div', 'finding');
      const expected = phone.expected_phone ? ' · 目标 /' + phone.expected_phone + '/' : '';
      item.append(el('strong', '', (phone.word ?? '') + expected));
      const observed = phone.observed_phone ? '声学候选 /' + phone.observed_phone + '/ · ' : '';
      item.append(el('p', '', observed + Number(phone.start_seconds).toFixed(2) + '–' + Number(phone.end_seconds).toFixed(2) + ' 秒'));
      if (phone.audio_url) {
        const replay = button('回听音素', 'play', 'button secondary slim');
        replay.addEventListener('click', () => playClip(phone.audio_url, '回听 ' + (phone.word ?? '') + ' 的音素'));
        item.append(replay);
      }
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
  return { section, close: () => lifecycle.abort() };
}
