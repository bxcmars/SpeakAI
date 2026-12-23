import { scorePanel } from './r003.mjs';
import { analyzePronunciation, getPronunciation } from './api.mjs';
import { phoneLesson } from './practice.mjs';
import { button, el, panel } from './ui.mjs';

const minimumRadarAxes = 3;
const labels = {
  pronunciation_accuracy: '发音准确度', overall: '综合得分', vowels: '元音', consonants: '辅音',
};
const scoreMessages = {
  calibration_required: '人工标注的评分校准通过后，这里会显示对应的分数。',
  short_sentence_calibration_required: '短句发音评分需要通过独立说话者验证的校准。',
  article_calibration_required: '整篇朗读评分需要单独验证的校准。',
  short_sentence_out_of_scope: '短句评分适用于不超过 20 个词或数字的单个完整句，录音时长须在 15 秒以内。',
  insufficient_acoustic_coverage: '本次录音中可可靠定位的词或音素较少，暂无法给出分数。',
  invalid_calibration: '本机评分校准文件无法读取。',
  calibration_mismatch: '本机评分校准与本次录音的范围或分析设置不匹配。',
  calibration_not_applicable: '本机校准与本次录音的模型设置或证据范围不匹配。',
  no_validated_dimensions: '本机校准文件里没有通过验证的维度。',
  outside_feature_range: '本次录音的声学特征超出评分校准的范围。',
  insufficient_axis_evidence: '本次录音缺少评分维度所需的声学证据。',
};
const axisMessages = {
  not_validated: '尚未通过评分校准。',
  insufficient_axis_evidence: '的声学证据不足。',
  outside_feature_range: '的声学特征超出校准范围。',
};
const exclusionMessages = {
  too_few_reference_words: '目标词数少于校准要求',
  insufficient_dictionary_coverage: '同时有可靠词时间和词典读法的目标词不足',
  insufficient_word_evidence: '可定位的目标词证据不足',
  too_few_target_phones: '目标音素数少于校准要求',
  insufficient_paired_phones: '可配对的音素证据不足',
  no_word_windows: '缺少可定位的词时间区间',
  no_dictionary_words: '发音词典缺少目标词',
  no_supported_phones: '未取得模型支持的音素证据',
  invalid_audio: '无法读取有效录音',
  model_unavailable: '本机声学模型暂不可用',
};

const svgPart = (tag, attributes) => {
  const item = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) item.setAttribute(key, value);
  return item;
};

function abilityChart(metrics, names = labels) {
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

function renderScores(container, result, scope) {
  const { scores, score_axis_reasons: axisReasons } = result;
  const axes = [
    ['pronunciation_accuracy', scores?.pronunciation_accuracy], ['overall', scores?.overall],
    ['vowels', scores?.dimensions?.vowels], ['consonants', scores?.dimensions?.consonants],
  ];
  const metrics = result.score_status === 'validated' && scope && result.score_scope === scope
    && scores?.scope === result.score_scope && scores.calibration_id ? axes.filter(([key, value]) =>
    Number.isFinite(value) && value >= 0 && value <= 100
    && scores.basis?.[key]?.source === 'independent_human_ratings'
    && !axisReasons?.[key]) : [];
  const abilities = metrics.filter(([key]) => key !== 'overall');
  if (!metrics.length) {
    const message = Object.hasOwn(scoreMessages, result.score_reason) ? scoreMessages[result.score_reason]
      : '本次录音暂无经过校准的发音分数。';
    container.append(el('p', 'muted', message));
    if (Array.isArray(result.score_exclusions)) {
      const reasons = result.score_exclusions.filter(code => Object.hasOwn(exclusionMessages, code))
        .map(code => exclusionMessages[code]);
      if (reasons.length) container.append(el('p', 'muted', reasons.join('，') + '。'));
    }
  } else {
    container.append(el('p', 'muted', result.score_scope === 'article' ? '正式分 · 整篇朗读校准' : '正式分 · 短句朗读校准'));
    if (abilities.length >= minimumRadarAxes) container.append(abilityChart(abilities));
    const list = el('dl', 'score-grid');
    for (const [key, value] of metrics) {
      const cell = el('div', 'score-cell');
      cell.append(el('dt', '', labels[key]), el('dd', '', value.toFixed(1) + ' / 100'));
      list.append(cell);
    }
    container.append(list);
    if (abilities.length < minimumRadarAxes) container.append(el('p', 'muted', '雷达图需要至少 ' + minimumRadarAxes + ' 项可评分维度。'));
  }
  for (const [reason, message] of Object.entries(axisMessages)) {
    const names = axes.filter(([key]) => axisReasons?.[key] === reason).map(([key]) => labels[key]);
    if (names.length) container.append(el('p', 'muted', names.join('、') + message));
  }
  return abilities.length;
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
  const scope = report.scope === 'sentence' ? 'short_sentence' : report.scope === 'article' ? 'article' : null;
  const section = panel('发音表现', 'volume');
  section.classList.add('acoustic-panel');
  const message = el('p', 'muted', '正在读取已保存的分析…');
  message.setAttribute('role', 'status');
  const resultBody = el('div', 'acoustic-results');
  const run = button('分析发音证据', 'volume');
  run.disabled = true;
  const lessons = el('a', 'button secondary slim', '查看音素示范与易混音');
  lessons.href = '#phonemes';
  const lifecycle = new AbortController();
  section.append(scorePanel(report.attempt_id, lifecycle.signal, playClip, abilityChart), el('h3', 'correction-title', '发音纠正'), message, run, resultBody, lessons);
  let result;
  let shown = 12;

  function draw() {
    resultBody.replaceChildren();
    if (!result || result.status === 'not_analyzed') {
      message.textContent = '先定位音素，再对照示范和原声练习。';
      return;
    }
    message.textContent = result.message || (result.phones?.length ? '展开音素并回听原声。' : '本次录音未取得可靠声学证据。');
    if (renderScores(resultBody, result, scope) < minimumRadarAxes) renderMeasurements(resultBody, report);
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
        replay.addEventListener('click', () => playClip(phone.audio_url, '回听 ' + (phone.word ?? '') + ' 的音素'));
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
