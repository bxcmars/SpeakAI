import { scorePanel } from './r003.mjs';
import { editReview, savedReview } from './api.mjs';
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

export function acousticPanel(report, {words = [], coach, reviewCache} = {}) {
  const section = panel('发音表现', 'volume');
  section.classList.add('acoustic-panel');
  const correction = el('div', 'r003-correction');
  correction.setAttribute('aria-live', 'polite');
  const lifecycle = new AbortController();
  const {signal} = lifecycle;
  const note = text => correction.replaceChildren(el('p', 'muted', text));
  section.append(scorePanel(report.attempt_id, signal, abilityChart),
    el('h3', 'correction-title', '发音纠正'), correction);

  function prompt(message) {
    const run = button('分析发音', 'volume', 'button secondary slim');
    run.onclick = () => {
      run.disabled = true;
      note('正在本机分析发音…');
      return load(true);
    };
    correction.replaceChildren(...(message ? [el('p', 'muted', message)] : []), run);
  }

  async function load(analyze) {
    if (signal.aborted) return;
    try {
      const id = report.attempt_id;
      const {items} = reviewCache?.get(id) ??
        await (analyze ? editReview(id, signal) : savedReview(id, signal));
      if (items === null) {
        if (!signal.aborted) prompt();
        return;
      }
      reviewCache?.set(id, {items});
      if (signal.aborted) return;
      const findings = [];
      for (const cue of items) {
        const word = words.find(w => w.start === cue.start && w.end === cue.end);
        const interval = cue.seconds;
        if (!word || !Array.isArray(interval) || interval.length !== 2 ||
            !interval.every(Number.isFinite) || interval[0] < 0 || interval[0] >= interval[1]) continue;
        const item = el('div', 'finding');
        item.append(el('strong', '', word.text));
        coach?.(item, {word, cue});
        findings.push(item);
      }
      if (!findings.length) return note('本次没有足够证据推荐复听片段。');
      correction.replaceChildren(el('p', 'muted', '以下词的发音可能与示范有差异，请结合上下文回听核对。'), ...findings);
    } catch {
      if (!signal.aborted) prompt('本机发音分析暂不可用，请稍后重试。');
    }
  }

  if (report.duration_seconds > 90 || words.filter(w =>
      w.start >= (report.start_offset ?? 0) && w.end <= (report.end_offset ?? Infinity)).length > 200) {
    note('发音纠正支持 90 秒、200 词以内的录音，请选段朗读。');
  } else {
    note('正在读取已保存的结果…');
    load(false);
  }
  return { section, close: () => lifecycle.abort() };
}
