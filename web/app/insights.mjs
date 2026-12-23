import { axisNames } from './r003.mjs';
import { getInsights, saveTask } from './api.mjs';
import { formatDate, localDay, routeFor } from './model.mjs';
import { button, el, link, panel, select } from './ui.mjs';

export const names = {
  alignment_review: '词时间需核听',
  suspected_omission: '疑似漏读', suspected_substitution: '疑似替换',
  suspected_repetition: '疑似重复', suspected_addition: '疑似增读',
};
const metrics = [
  ['recognized_wpm', '识别词速（词/分）'], ['issue_count', '疑似问题（处）'], ['omission_count', '疑似漏读（处）'],
  ['pause_seconds', '停顿时长（秒）'],
  ['pronunciation_accuracy', '经校准的发音准确度'], ['overall', '经校准的综合得分'],
  ['vowels', '经校准的元音表现'], ['consonants', '经校准的辅音表现'],
];
const scoreMetrics = new Set(['pronunciation_accuracy', 'overall', 'vowels', 'consonants']);

function trend(points, name, key) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const shape = (tag, attributes) => {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [attribute, value] of Object.entries(attributes)) node.setAttribute(attribute, value);
    return node;
  };
  svg.setAttribute('viewBox', '0 0 540 145');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', name + '变化图，具体数据见下方');
  svg.classList.add('insight-chart');
  const ceiling = Object.hasOwn(axisNames, key) || scoreMetrics.has(key) ? 100 : Math.max(1, ...points.map(point => point[key]));
  const first = Date.parse(points[0].created_at);
  const last = Date.parse(points.at(-1).created_at);
  const xOf = (point, index) => 35 + (last === first ? index / (points.length - 1)
    : (Date.parse(point.created_at) - first) / (last - first)) * 481;
  const yOf = point => 119 - 95 * point[key] / ceiling;
  for (const y of [24, 71.5, 119]) svg.append(shape('line', { x1: 35, x2: 516, y1: y, y2: y, class: 'graph-grid' }));
  const floor = shape('text', { x: 25, y: 123, 'text-anchor': 'end' });
  floor.textContent = '0';
  const top = shape('text', { x: 29, y: 29, 'text-anchor': 'end' });
  top.textContent = Number(ceiling.toFixed(1));
  const sameDay = localDay(new Date(first)) === localDay(new Date(last));
  const formatter = new Intl.DateTimeFormat('zh-CN', sameDay ? { hour: '2-digit', minute: '2-digit' }
    : { month: 'numeric', day: 'numeric' });
  const start = shape('text', { x: 35, y: 138 });
  start.textContent = formatter.format(first);
  const end = shape('text', { x: 516, y: 138, 'text-anchor': 'end' });
  end.textContent = formatter.format(last);
  svg.append(floor, top, start, end, shape('polyline', {
    points: points.map((point, index) => xOf(point, index) + ',' + yOf(point)).join(' '), class: 'insight-line',
  }));
  points.forEach((point, index) => svg.append(shape('circle', { cx: xOf(point, index), cy: yOf(point), r: 3, class: 'insight-dot' })));
  return svg;
}

export function insightsPanel(articles, history, dateRange, initial, onSelection) {
  const result = panel('专项训练与能力变化', 'target');
  result.id = 'practice-insights';
  result.classList.add('insights-panel');
  if (!articles.length) {
    result.append(el('p', 'muted', '保存文章并完成首读后，就可以生成专项练习。'));
    return result;
  }
  const chooser = el('div', 'insight-controls');
  const article = select('专项练习文章', articles.map(item => [
    item.article_id, item.title + (item.deleted ? '（已删除）' : ''),
  ]));
  article.value = history.find(item => !item.deleted)?.article_id ?? articles[0].article_id;
  const version = select('能力变化文章版本', []);
  const metric = select('能力变化指标', metrics);
  const queue = el('section', 'recommendation-list');
  const formal = el('div', 'insight-history');
  const historyView = el('div', 'insight-history');
  const reading = select('选择首读记录', []);
  const filter = select('筛选专项任务', [['all', '全部任务'], ['focus', '重点练习'], ...Object.entries(names)]);
  let shown = 6;
  chooser.append(article, version, reading);
  result.append(chooser, formal, queue, historyView);
  let latest;
  let request;
  const cutoff = new Date();
  if (dateRange !== 'all') cutoff.setDate(cutoff.getDate() - Number(dateRange) + 1);

  function updateVersions() {
    const options = new Map();
    const current = articles.find(item => String(item.article_id) === article.value);
    for (const reading of history.filter(item => String(item.article_id) === article.value)) {
      if (reading.version_id === current?.version_id) continue;
      options.set(reading.version_id, '第 ' + reading.version + ' 版');
    }
    const choices = select('', [['', '当前文章版本'], ...Array.from(options)]);
    version.replaceChildren(...choices.children);
    version.selectedIndex = 0;
  }

  function updateReadings(preferred) {
    const versionId = version.value || articles.find(item => String(item.article_id) === article.value)?.version_id;
    const rows = history.filter(row => String(row.article_id) === article.value && String(row.version_id) === String(versionId));
    const choices = rows.map((row, index) => [row.attempt_id,
      '首读 ' + (rows.length - index) + ' · ' + formatDate(row.created_at) + ' · 重读 ' + row.retry_count + ' 次']);
    reading.replaceChildren(...select('', choices.length ? choices : [['', '本版暂无首读']]).children);
    reading.disabled = !rows.length;
    reading.value = rows.find(row => row.attempt_id === preferred)?.attempt_id ?? rows[0]?.attempt_id ?? '';
  }

  function formalHistory() {
    formal.replaceChildren(el('h3', '', '历史成绩 · R003'));
    const groups = new Map();
    for (const item of latest.r003_history || []) {
      const date = new Date(item.created_at);
      if (!Number.isFinite(date.getTime()) || (dateRange !== 'all' && localDay(date) < localDay(cutoff))) continue;
      const key = JSON.stringify([item.version_id, item.scope, item.range, item.engine, item.rubric]);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(item);
    }
    if (!groups.size) {
      formal.append(el('p', 'muted', '当前范围暂无正式成绩。在朗读报告中开启正式评分后，本轮会计入统计。'));
      return;
    }
    const choose = select('正式成绩范围', Array.from(groups.values(), ([item], i) => [String(i),
      item.engine + ' · ' + (item.scope === 'article' ? '全文' : (item.scope === 'selection' ? '首读' : '重读') + ' · 原文第 ' + (item.range[0]+1) + '–' + item.range[1] + ' 字符')]));
    const axis = select('正式成绩指标', []);
    const view = el('div', 'r003-output');
    const names = {overall:'正式综合分', ...axisNames};
    const current = () => Array.from(groups.values())[Number(choose.value)];
    function draw() {
      const key = axis.value;
      const points = current().filter(p => Number.isFinite(p[key])).sort((a,b) => Date.parse(a.created_at)-Date.parse(b.created_at));
      const values = points.map(p => p[key]);
      const mean = values.reduce((a,b) => a+b,0) / values.length;
      view.replaceChildren(el('strong', '', values.length + ' 次 · 均分 ' + mean.toFixed(2) +
        ' · 最高 ' + Math.max(...values).toFixed(2) + ' · 最近 ' + values.at(-1).toFixed(2)));
      if (points.length > 1) view.append(trend(points, names[key], key));
      else view.append(el('p', 'muted', '同一范围再完成一次正式评分即可查看趋势。'));
      const entries = el('details', 'trend-details');
      entries.append(el('summary', '', '查看每次成绩'));
      for (const p of points.slice().reverse()) entries.append(el('p', '', formatDate(p.created_at) + ' · ' + p[key].toFixed(2)));
      view.append(entries);
    }
    function changeGroup() {
      const options = Object.entries(names).filter(([k]) => current().some(p => Number.isFinite(p[k])));
      axis.replaceChildren(...select('', options).children);
      axis.selectedIndex = 0;
      draw();
    }
    choose.onchange = changeGroup;
    axis.onchange = draw;
    formal.append(choose, axis, view);
    changeGroup();
  }

  function updateHistory() {
    if (!latest) return;
    const key = metric.value;
    const label = metrics.find(([value]) => value === key)[1];
    const usable = latest.points.filter(point => Number.isFinite(point[key]) && Number.isFinite(Date.parse(point.created_at))
      && (dateRange === 'all' || localDay(new Date(point.created_at)) >= localDay(cutoff)))
      .sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at));
    historyView.replaceChildren(el('h3', '', '同口径变化 · 版本 ' + latest.version), metric);
    if (latest.excluded) historyView.append(el('p', 'muted', latest.excluded + ' 次记录的评测口径或时间信息不同。'));
    if (usable.length < 2) {
      historyView.append(el('p', 'muted', scoreMetrics.has(key)
        ? '当前范围需要至少两次使用同一套校准的有效分数。'
        : '当前范围需要至少两次可比较的记录才能绘图。'));
      return;
    }
    historyView.append(trend(usable, label, key));
    const entries = el('details', 'trend-details');
    entries.append(el('summary', '', '查看每次测量'));
    const list = el('ul');
    for (const point of usable) list.append(el('li', '', formatDate(point.created_at) + ' · ' + point[key]));
    entries.append(list);
    historyView.append(entries);
  }

  function practiceQueue(selected) {
    const hidden = el('details', 'trend-details');
    queue.querySelector('audio')?.pause();
    const heading = el('div', 'practice-heading');
    const counts = el('h3');
    heading.append(counts, filter);
    queue.replaceChildren(heading);
    if (!latest.recommendations.length) queue.append(el('p', 'muted', selected?.deleted
      ? '恢复文章后即可继续专项练习。' : '这个版本目前没有建议重读的句段。'));
    const replay = el('audio', 'clip-player');
    replay.controls = true;
    replay.hidden = true;
    const note = el('p', 'muted', '先核听原声，再决定是否重读。重点和跳过标记按首读记录保存在本机。');
    let skipped = 0;
    const tasks = latest.recommendations.map(suggestion => ({
      suggestion, skip: suggestion.skipped, focus: suggestion.focus,
    })).sort((a, b) => Number(b.focus) - Number(a.focus));
    const active = tasks.filter(task => !task.skip);
    counts.textContent = '待核听 ' + active.length + ' 段 · 重点 ' + active.filter(task => task.focus).length + ' 段';
    filter.disabled = !tasks.length;
    const matching = active.filter(task => filter.value === 'all' || (filter.value === 'focus'
      ? task.focus : task.suggestion.issues.some(issue => issue.kind === filter.value)));
    if (!matching.length && tasks.length) queue.append(el('p', 'muted', active.length
      ? '没有符合筛选条件的句段，可切换至全部任务。' : '所有句段均已跳过，可在下方恢复。'));
    for (const { suggestion, skip, focus } of [...matching.slice(0, shown), ...tasks.filter(task => task.skip)]) {
      const row = el('div', 'finding' + (focus && !skip ? ' focus-task' : ''));
      const words = Array.from(new Set(suggestion.issues.map(issue =>
        [names[issue.kind], issue.expected || issue.spoken].filter(Boolean).join(' · '))));
      row.append(el('strong', '', suggestion.text), el('p', '', words.join('、')));
      row.append(link('练习这个句段', routeFor('training', {
        article: suggestion.article_id, attempt: suggestion.attempt_id, segment: suggestion.segment_id,
      }), 'play', 'button secondary slim'));
      for (const issue of suggestion.issues) {
        if (!issue.audio_url) continue;
        const label = '核听 ' + (issue.expected || issue.spoken || '原声');
        const listen = button(label, 'volume', 'button secondary slim');
        listen.addEventListener('click', async () => {
          row.append(replay);
          replay.hidden = false;
          replay.setAttribute('aria-label', label);
          replay.src = issue.audio_url;
          try { await replay.play(); } catch (error) {
            if (error.name !== 'AbortError') note.textContent = '无法播放这段原声。请打开原朗读记录检查录音。';
          }
        });
        row.append(listen);
      }
      if (!skip) {
        const mark = button(focus ? '取消重点' : '设为重点', 'star', 'button secondary slim mark-focus');
        mark.setAttribute('aria-pressed', String(focus));
        mark.addEventListener('click', () => update('focus', !focus));
        row.append(mark);
      }
      const toggle = button(skip ? '恢复练习' : '暂时跳过', null, 'button secondary slim');
      toggle.addEventListener('click', () => update('skipped', !skip));
      async function update(field, value) {
        const current = latest;
        for (const control of row.querySelectorAll('button')) control.disabled = true;
        try {
          Object.assign(suggestion, await saveTask(suggestion, field, value));
          if (latest !== current) return;
          replay.pause();
          practiceQueue(selected);
          filter.focus({ preventScroll: true });
        } catch {
          note.textContent = '未能保存标记，请重试。';
          for (const control of row.querySelectorAll('button')) control.disabled = false;
        }
      }
      row.append(toggle);
      if (skip) skipped++;
      (skip ? hidden : queue).append(row);
    }
    if (matching.length > shown) {
      const more = button('再看 ' + Math.min(6, matching.length - shown) + ' 个句段', 'chevron');
      more.addEventListener('click', () => { shown += 6; practiceQueue(selected); });
      queue.append(more);
    }
    if (latest.recommendations.length) queue.append(note);
    if (skipped) {
      hidden.prepend(el('summary', '', '已跳过 ' + skipped + ' 个句段'));
      queue.append(hidden);
    }
  }

  async function load() {
    request?.abort();
    filter.value = 'all';
    shown = 6;
    onSelection?.(history.find(row => row.attempt_id === reading.value));
    const controller = new AbortController();
    request = controller;
    latest = null;
    const selected = articles.find(item => String(item.article_id) === article.value);
    queue.querySelector('audio')?.pause();
    queue.replaceChildren(el('p', 'muted', '正在读取该版本的练习…'));
    formal.replaceChildren();
    historyView.replaceChildren();
    try {
      const info = await getInsights(article.value, version.value, controller.signal, reading.value);
      if (controller.signal.aborted || !result.isConnected) return;
      for (const task of info.recommendations) {
        const key = [task.version_id, task.attempt_id, task.segment_id].join('.');
        for (const [field, prefix] of [['focus', 'speakai.focus.'], ['skipped', 'speakai.skip.']]) {
          let saved;
          try { saved = localStorage.getItem(prefix + key); } catch { continue; }
          if (saved !== '1') continue;
          Object.assign(task, await saveTask(task, field, true, true));
          try { localStorage.removeItem(prefix + key); } catch {}
        }
      }
      if (controller.signal.aborted || !result.isConnected) return;
      latest = info;
      formalHistory();
      practiceQueue(selected);
      updateHistory();
    } catch (error) {
      if (controller.signal.aborted || !result.isConnected) return;
      const retry = button('重试', 'reset');
      retry.addEventListener('click', load);
      queue.replaceChildren(el('p', 'muted', error.message), retry);
    }
  }

  article.addEventListener('change', () => { updateVersions(); updateReadings(); load(); });
  version.addEventListener('change', () => { updateReadings(); load(); });
  reading.addEventListener('change', load);
  filter.addEventListener('change', () => {
    shown = 6;
    practiceQueue(articles.find(item => String(item.article_id) === article.value));
    filter.focus({ preventScroll: true });
  });
  metric.addEventListener('change', updateHistory);
  result.selectReading = row => {
    if (row) article.value = String(row.article_id);
    updateVersions();
    if (row && Array.from(version.options).some(option => option.value === String(row.version_id))) {
      version.value = String(row.version_id);
    }
    updateReadings(row?.attempt_id);
    load();
  };
  result.selectReading(initial);
  return result;
}
