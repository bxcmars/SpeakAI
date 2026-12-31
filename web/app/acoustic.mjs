import { scorePanel } from './r003.mjs';
import { editReview, analyzePronunciation, getPronunciation } from './api.mjs';
import { phoneLesson, replayTarget } from './practice.mjs';
import { el, panel } from './ui.mjs';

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

function* replayWords(words, report, cues) {
  for (const cue of cues) {
    const interval = cue?.seconds;
    if (!Array.isArray(interval) || interval.length !== 2 || !interval.every(Number.isFinite)
        || interval[0] < 0 || interval[0] >= interval[1]) continue;
    const word = replayTarget(words, report, cue);
    if (word) yield {word, cue};
  }
}

function correctionWords(targets, phones) {
  const groups = new Map();
  for (const {word, cue} of targets) {
    const interval = cue.seconds;
    for (const phone of phones) {
      if (phone.start_offset !== word.start || phone.end_offset !== word.end ||
          phone.quality !== 'candidate' || !phone.audio_url ||
          !(phone.start_seconds >= 0 && phone.start_seconds < phone.end_seconds &&
            phone.start_seconds < interval[1] && interval[0] < phone.end_seconds)) continue;
      const target = phoneLesson(phone.expected_phone);
      const heard = phoneLesson(phone.observed_phone);
      if (!target || !heard || target.ipa === heard.ipa) continue;
      if (!groups.has(word)) groups.set(word, {word, cue, tips:new Map()});
      groups.get(word).tips.set(target.ipa, target.tip);
    }
  }
  return [...groups.values()];
}

export function acousticPanel(report, {words = [], coach} = {}) {
  const section = panel('发音表现', 'volume');
  section.classList.add('acoustic-panel');
  const correction = el('div', 'r003-correction');
  correction.setAttribute('aria-live', 'polite');
  const lifecycle = new AbortController();
  const {signal} = lifecycle;
  let analysis;
  const note = text => correction.replaceChildren(el('p', 'muted', text));

  async function analyze() {
    const saved = await getPronunciation(report.attempt_id, signal);
    if (signal.aborted || saved.status !== 'not_analyzed') return saved;
    return analyzePronunciation(report.attempt_id, signal);
  }

  async function show(targets) {
    if (!targets) return note('本轮缺少可定位的发音证据。');
    if (!targets.length) return note('已分析的片段中没有需要重点练习的词。');
    if (analysis) return;
    note('正在核对建议复听的单词…');
    try {
      analysis = analyze();
      const result = await analysis;
      if (signal.aborted) return;
      const groups = correctionWords(targets, result.phones ?? []);
      if (!groups.length) return note('现有证据不足以给出具体的纠正建议。');
      correction.replaceChildren();
      for (const group of groups) {
        const item = el('div', 'finding');
        item.append(el('strong', '', group.word.text));
        for (const [ipa, tip] of group.tips) item.append(el('p', '', '建议核对 /' + ipa + '/。' + tip));
        coach?.(item, group);
        correction.append(item);
      }
    } catch {
      analysis = null;
      if (!signal.aborted) note('本次发音分析未完成，请稍后重新打开报告。');
    }
  }
  function onEvidence(cues) {
    const targets = Array.isArray(cues) ? [...replayWords(words, report, cues)] : null;
    show(cues?.length && !targets?.length ? null : targets);
    return targets?.[0]?.word.text;
  }
  const extra = el('div', 'r003-correction');
  const trigger = el('button', 'button secondary slim', '多路径复听（实验）');
  trigger.type = 'button';
  const output = el('div', 'r003-correction');
  output.setAttribute('aria-live', 'polite');
  trigger.onclick = async () => {
    trigger.disabled = true;
    output.replaceChildren(el('p', 'muted', '正在本机分析，首次加载可能需要一分钟…'));
    try {
      const {items} = await editReview(report.attempt_id, signal);
      if (signal.aborted) return;
      output.replaceChildren();
      for (const cue of items) {
        const word = words.find(w => w.start === cue.start && w.end === cue.end);
        if (!word) continue;
        const item = el('div', 'finding');
        item.append(el('strong', '', word.text));
        coach?.(item, {word, cue});
        output.append(item);
      }
      if (!output.children.length) output.append(el('p', 'muted', '没有可定位的复听片段。'));
      trigger.hidden = true;
    } catch (error) {
      if (signal.aborted) return;
      output.replaceChildren(el('p', 'muted', report.duration_seconds > 90
        ? '实验复听仅支持 90 秒以内的录音。' : '多路径复听暂不可用，原有分析仍可使用。'));
      trigger.disabled = false;
    }
  };
  extra.append(trigger, el('p', 'muted', '最多推荐 3 个词。缺音误报较多，请对照原声核听，不计入成绩。'), output);
  section.append(scorePanel(report.attempt_id, signal, abilityChart, correction, onEvidence),
    el('h3', 'correction-title', '发音纠正'), correction, extra);
  return { section, close: () => lifecycle.abort() };
}
