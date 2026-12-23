import { wordBankPanel } from './word-bank.mjs';
import { getReviewWords, clearHistory, deleteAttempt, allHistory, compareReadings, listArticles, listDeletedArticles } from './api.mjs';
import { insightsPanel } from './insights.mjs';
import { dailyDurations, duration, formatDate, localDay, recentFirst, routeFor } from './model.mjs';
import { askConfirmation, button, el, heading, icon, link, panel, select, showError, stat, statusBox } from './ui.mjs';

const reasons = {
  scope: '请选择两次整篇首读。',
  version: '两条记录来自不同文章版本。',
  assessment: '两条记录的评测版本不同或未记录。',
  model_unknown: '早期记录缺少完整的识别配置。',
  model: '两条记录的识别设置不同。',
};
const ranges = [['7', '近 7 天'], ['30', '近 30 天'], ['all', '全部']];

function trend(firsts, retries, since) {
  const chart = panel('学习趋势', 'chart');
  const days = dailyDurations([...firsts, ...retries]);
  const counts = new Map();
  for (const retry of retries) {
    const key = localDay(new Date(retry.created_at));
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  const mastery = el('p', 'muted', '正在读取词库…');
  chart.append(el('p', 'muted', '每日录音时长 · 含首读和重读'), mastery);
  const changes = el('details', 'trend-details');
  changes.hidden = true;
  chart.append(changes);
  getReviewWords().then(({ words, mastery_daily = [] }) => {
    const events = mastery_daily.filter(row => !since || row.day >= since);
    if (events.length) {
      changes.hidden = false;
      changes.append(el('summary', '', '掌握标记变化 · 所选时段'));
      for (const row of events) changes.append(el('p', '', row.day + ' · 标为掌握 ' + row.gained + ' 次 · 取消 ' + row.removed + ' 次'));
    }
    const mastered = words.filter(w => w.status === 'mastered').length;
    const focus = words.filter(w => w.status === 'focus').length;
    mastery.textContent = '当前词库 · 自标已掌握 ' + mastered + ' / ' + words.length + ' 词 · 重点练习 ' + focus + ' 词（不限日期）';
  }).catch(() => { mastery.textContent = '暂时无法读取词库状态。'; });
  if (days.length) {
    const details = el('details', 'trend-details');
    details.append(el('summary', '', '查看每日时长与重读次数'));
    const values = el('ul');
    for (const day of days) values.append(el('li', '', day.day + ' · ' + duration(day.seconds) + ' · 重读 ' + (counts.get(day.day) ?? 0) + ' 次'));
    details.append(values);
    chart.append(details);
  }
  if (days.length < 2) {
    chart.append(statusBox('至少两天的练习可生成趋势图', days.length
      ? '当前范围只有一天记录。可以切到「全部」查看更早的练习。'
      : '提交录音后可查看每日时长。', 'chart'));
    return chart;
  }
  const plot = el('div', 'trend-plot');
  const canvas = el('canvas');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', '每日录音总时长折线图，各日数据见上方明细');
  plot.append(canvas);
  chart.append(plot);

  const format = new Intl.DateTimeFormat('zh-CN', { month: 'numeric', day: 'numeric' });
  const toDate = day => new Date(day + 'T00:00:00');
  const dayIndex = day => Date.parse(day + 'T00:00:00Z') / 86400000;
  const amounts = days.map(day => day.seconds);
  const unit = Math.max(...amounts) >= 120 ? '分钟' : '秒';
  const divisor = unit === '分钟' ? 60 : 1;
  const increment = Math.max(1, Math.ceil(Math.max(...amounts) / divisor / 4));
  const maximum = increment * 4;
  const start = dayIndex(days[0].day);
  const end = dayIndex(days.at(-1).day);
  const draw = () => {
    const width = plot.clientWidth;
    const height = plot.clientHeight;
    if (!width || !height) return;
    const density = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    const context = canvas.getContext('2d');
    if (!context) return;
    context.scale(density, density);
    const left = 47;
    const top = 29;
    const right = width - 32;
    const bottom = height - 32;
    const x = day => left + (dayIndex(day) - start) / (end - start) * (right - left);
    const y = seconds => bottom - seconds / divisor / maximum * (bottom - top);
    context.font = '12px "Segoe UI", sans-serif';
    context.fillStyle = '#646680';
    context.textAlign = 'left';
    context.fillText(unit, 3, 13);
    context.textAlign = 'right';
    for (let index = 0; index <= 4; index += 1) {
      const value = increment * index;
      const heightAtValue = y(value * divisor);
      context.fillText(value, left - 9, heightAtValue + 4);
      context.strokeStyle = '#eeedf6';
      context.beginPath();
      context.moveTo(left, heightAtValue);
      context.lineTo(right, heightAtValue);
      context.stroke();
    }
    context.textAlign = 'center';
    const slots = Math.max(2, Math.min(7, Math.floor(width / 75)));
    const labelIndices = new Set(Array.from({ length: slots }, (_, index) => Math.round(index / (slots - 1) * (days.length - 1))));
    for (const index of labelIndices) {
      const point = days[index];
      const position = x(point.day);
      if (index !== 0 && index !== days.length - 1 && (position - left < 31 || right - position < 31)) continue;
      context.fillText(format.format(toDate(point.day)), position, bottom + 21);
    }
    context.beginPath();
    context.moveTo(left, bottom);
    for (const point of days) context.lineTo(x(point.day), y(point.seconds));
    context.lineTo(right, bottom);
    context.closePath();
    context.fillStyle = '#f0edff';
    context.fill();

    context.strokeStyle = '#6c5ce7';
    context.lineWidth = 2.25;
    context.beginPath();
    days.forEach((point, index) => {
      if (index === 0) context.moveTo(x(point.day), y(point.seconds));
      else context.lineTo(x(point.day), y(point.seconds));
    });
    context.stroke();
    context.fillStyle = '#6c5ce7';
    for (const point of days) {
      context.beginPath();
      context.arc(x(point.day), y(point.seconds), 3.6, 0, Math.PI * 2);
      context.fill();
    }
  };
  let lastWidth = 0;
  const observer = new ResizeObserver(() => {
    if (!chart.isConnected) { observer.disconnect(); return; }
    if (!plot.clientWidth || lastWidth === plot.clientWidth) return;
    lastWidth = plot.clientWidth;
    draw();
  });
  observer.observe(plot);
  return chart;
}

function comparisonPanel(records, articles) {
  const section = panel('对比两次首读', 'target');
  const byArticle = new Map();
  for (const reading of records) {
    if (reading.first_kind) continue;
    if (!byArticle.has(reading.article_id)) byArticle.set(reading.article_id, []);
    byArticle.get(reading.article_id).push(reading);
  }
  const eligible = articles.filter(article => byArticle.get(article.article_id)?.length > 1);
  if (!eligible.length) {
    section.append(el('p', 'muted', '同一篇文章至少有两次全文首读时，可在这里对比。'));
    return section;
  }
  const article = select('对比文章', eligible.map(item => [item.article_id, item.title]));
  const left = select('基准首读', []);
  const right = select('对照首读', []);
  const run = button('对比首读', 'arrow', 'button primary');
  const form = el('div', 'comparison-form');
  const result = el('div', 'comparison-result');
  for (const [label, node] of [['文章', article], ['基准首读', left], ['对照首读', right]]) {
    const field = el('label', 'field', label);
    field.append(node);
    form.append(field);
  }
  form.append(run);
  section.append(form, result);

  function listAttempts() {
    const candidates = byArticle.get(Number(article.value));
    const options = candidates.map((reading, index) => [reading.attempt_id, formatDate(reading.created_at)
      + ' · 第 ' + reading.version + ' 版 · #' + (candidates.length - index)]);
    left.replaceChildren(...select('', options).children);
    right.replaceChildren(...select('', options).children);
    left.selectedIndex = 1;
    right.selectedIndex = 0;
    result.replaceChildren();
  }
  article.addEventListener('change', listAttempts);
  left.addEventListener('change', () => result.replaceChildren());
  right.addEventListener('change', () => result.replaceChildren());
  listAttempts();
  run.addEventListener('click', async () => {
    if (left.value === right.value) { result.textContent = '请选择两条不同的首读。'; return; }
    for (const control of [article, left, right, run]) control.disabled = true;
    result.textContent = '正在对比…';
    try {
      const data = await compareReadings(article.value, left.value, right.value);
      if (!data.comparable) {
        result.textContent = reasons[data.reason] ?? '两条记录的评测口径不同，请选同一版本且使用相同识别设置的记录。';
        return;
      }
      const metrics = el('div', 'comparison-metrics');
      for (const [label, entry] of [['基准首读', data.baseline], ['对照首读', data.candidate]]) {
        const column = el('div', 'finding');
        column.append(el('strong', '', label), el('p', '', '录音 ' + duration(entry.duration_seconds) +
          ' · 识别词速 ' + (entry.recognized_wpm == null ? '—' : entry.recognized_wpm + ' 词/分') +
          ' · 疑似漏读 ' + (entry.omission_count ?? '—')));
        if (entry.audio_url) column.append(comparisonAudio(entry.audio_url, label, result));
        metrics.append(column);
      }
      result.replaceChildren(metrics);
      for (const change of data.omissions ?? []) {
        const line = el('div', 'finding');
        const labels = { both: '两次均提示', baseline_only: '仅基准提示', candidate_only: '仅对照提示' };
        line.append(el('strong', '', change.expected + ' · ' + (labels[change.status] ?? '待回听')));
        if (change.baseline_audio_url) line.append(comparisonAudio(change.baseline_audio_url, '基准片段 ' + change.expected, result));
        if (change.candidate_audio_url) line.append(comparisonAudio(change.candidate_audio_url, '对照片段 ' + change.expected, result));
        result.append(line);
      }
    } catch (error) {
      result.textContent = '对比失败。' + error.message;
    } finally {
      for (const control of [article, left, right, run]) control.disabled = false;
    }
  });
  return section;
}

function comparisonAudio(path, label, parent) {
  const audio = el('audio', 'audio');
  audio.setAttribute('aria-label', label);
  audio.controls = true;
  audio.preload = 'none';
  audio.src = path;
  audio.addEventListener('play', () => {
    for (const other of parent.querySelectorAll('audio')) if (other !== audio) other.pause();
  });
  return audio;
}

const sections = {
  overview: ['学习记录', 'chart', '回顾每一次朗读，继续下一次练习。'],
  practice: ['专项训练', 'target', '选择文章和首读记录，核听原声，重练重点句段。'],
  words: ['个人薄弱词库', 'book', '按出现频次回顾单词，安排下一次复习。'],
  compare: ['对比首读', 'target', '选择同一版本的两次首读，查看变化。'],
};

export async function showRecords(root, { route, navigate, reload, replaceRoute }) {
  const view = Object.hasOwn(sections, route.view) ? route.view : 'overview';
  const [title, , description] = sections[view];
  document.title = title + ' · SpeakAI';
  const layout = el('div', 'shell');
  const rail = el('nav', 'rail');
  rail.setAttribute('aria-label', '学习记录分页面');
  for (const [key, [label, glyph]] of Object.entries(sections)) {
    const target = key === 'overview' ? '#records' : routeFor('records', { view: key });
    const item = link(label, target, glyph, 'rail-link');
    if (view === key) item.setAttribute('aria-current', 'page');
    rail.append(item);
  }
  const content = el('div', 'workspace records-workspace');
  const head = el('section', 'workspace-heading');
  const tabs = el('div', 'date-tabs');
  head.append(heading(title, description));
  if (view === 'overview' || view === 'practice') head.append(tabs);
  const body = el('div', 'record-body');
  const loading = el('p', 'panel notice', '正在读取练习记录…');
  loading.setAttribute('role', 'status');
  body.append(loading);
  content.append(head, body);
  layout.append(rail, content);
  root.replaceChildren(layout);
  const openPractice = attempt => navigate(routeFor('records', { view: 'practice', attempt }));
  if (view === 'words') {
    body.replaceChildren(wordBankPanel(task => openPractice(task.attempt_id)));
    return;
  }
  let dateRange = '7';
  let shown = 12;
  let showRetries = false;
  let clearing = false;
  const notice = el('p', 'clear-notice');
  notice.setAttribute('role', 'status');
  head.after(notice);
  async function removeReading(item) {
    const related = (item.retries || []).map(r => r.attempt_id);
    const kind = item.first_attempt_id ? '重读' : '首读';
    const impact = related.length
      ? '将同时删除关联的 ' + related.length + ' 条重读（含其他日期），共 ' + (related.length + 1) + ' 条记录。'
      : '只删除这次' + kind + '及其评测结果。';
    if (clearing || !await askConfirmation('删除这次' + kind + '？', '确认删除', '《' + item.title + '》\n' +
        '第 ' + item.version + ' 版 · ' + formatDate(item.created_at) + ' · ' + duration(item.duration_seconds) +
        '\n\n' + impact + '\n保留文章和本机录音。删除前自动备份数据库，恢复需手动操作。')) return;
    clearing = true;
    notice.textContent = '正在备份并删除记录…';
    render();
    try {
      const result = await deleteAttempt(item.attempt_id, related);
      if (item.first_attempt_id) {
        const first = history.find(row => row.attempt_id === item.first_attempt_id);
        first.retries = first.retries.filter(row => row.attempt_id !== item.attempt_id);
        first.retry_count = first.retries.length;
      } else {
        history = history.filter(row => row.attempt_id !== item.attempt_id);
      }
      notice.textContent = '已删除 ' + (1 + related.length) + ' 条记录。数据库备份位于 local/db/backups/' + result.backup;
    } catch (error) {
      notice.textContent = error instanceof TypeError ? '连接中断，请刷新确认删除结果。' : error.message;
    } finally {
      clearing = false;
      render();
      notice.scrollIntoView({ block: 'nearest' });
    }
  }

  async function clearAll() {
    const ids = history.flatMap(row => [row.attempt_id, ...row.retries.map(item => item.attempt_id)]);
    if (clearing || !ids.length || !await askConfirmation('清空学习记录？', '全部清空',
      '确定清空所有日期的 ' + ids.length + ' 条首读和重读记录吗？\n\n'
      + '同时清空评测结果、专项任务和薄弱词库。保留文章、收藏和本机录音。\n'
      + '清空前将自动备份数据库，恢复需手动操作。')) return;
    clearing = true;
    notice.textContent = '正在备份学习记录…';
    render();
    try {
      const result = await clearHistory(ids);
      history = [];
      showRetries = false;
      notice.textContent = '学习记录已清空。数据库备份位于 local/db/backups/' + result.backup;
    } catch (error) {
      notice.textContent = error instanceof TypeError ? '连接中断，请刷新确认清空结果。' : error.message;
    } finally {
      clearing = false;
      render();
      notice.scrollIntoView({ block: 'center' });
    }
  }
  let selectedReading;
  let articles;
  let history;

  const rangeButtons = ranges.map(([key, label]) => {
    const control = button(label, null, 'date-tab');
    control.addEventListener('click', () => { dateRange = key; shown = 12; render(); });
    tabs.append(control);
    return control;
  });
  function render() {
    rangeButtons.forEach((control, index) => control.setAttribute('aria-pressed', String(ranges[index][0] === dateRange)));
    if (!history) return;
    for (const player of body.querySelectorAll('audio')) player.pause();
    if (view === 'compare') {
      const compare = comparisonPanel(history, articles);
      compare.id = 'comparison';
      body.replaceChildren(compare);
      return;
    }
    if (view === 'practice') {
      body.replaceChildren(insightsPanel(articles, history, dateRange, selectedReading, row => {
        selectedReading = row;
        replaceRoute(routeFor('records', { view, attempt: row?.attempt_id }));
      }));
      return;
    }
    const cutoff = new Date();
    if (dateRange !== 'all') cutoff.setDate(cutoff.getDate() - Number(dateRange) + 1);
    const firstDay = localDay(cutoff);
    const inRange = record => dateRange === 'all' || (record.created_at && localDay(new Date(record.created_at)) >= firstDay);
    const firsts = history.filter(inRange);
    const retries = history.flatMap(parent => parent.retries.map(retry => ({
      ...retry, title: parent.title, article_id: parent.article_id, version: parent.version,
      version_id: parent.version_id, deleted: parent.deleted,
    }))).filter(inRange).sort(recentFirst);
    const records = showRetries ? retries : firsts;
    const stats = el('div', 'stats record-stats');
    const elapsed = [...firsts, ...retries].reduce((total, item) => total + (Number.isFinite(item.duration_seconds) ? item.duration_seconds : 0), 0);
    stats.append(stat('练习过的文章', new Set([...firsts, ...retries].map(item => item.article_id)).size + ' 篇', 'book'),
      stat('累计朗读时长', duration(elapsed), 'clock', 'green'),
      stat('首读 / 重读', firsts.length + ' / ' + retries.length + ' 次', 'mic', 'blue'));
    const list = panel('练习记录', 'clock');
    const clear = button('清空学习记录', null, 'button slim clear-history');
    clear.disabled = clearing || !history.length;
    clear.onclick = clearAll;
    const bar = el('div', 'record-heading');
    list.prepend(bar);
    bar.append(list.querySelector('.panel-title'), clear);
    const kinds = el('div', 'date-tabs record-kinds');
    for (const [retry, label] of [[false, '首读 ' + firsts.length], [true, '重读 ' + retries.length]]) {
      const tab = button(label, null, 'date-tab');
      tab.setAttribute('aria-pressed', String(showRetries === retry));
      tab.addEventListener('click', () => {
        showRetries = retry;
        shown = 12;
        render();
        body.querySelector('.record-kinds [aria-pressed=true]').focus({ preventScroll: true });
      });
      kinds.append(tab);
    }
    list.append(kinds);
    if (!records.length) {
      list.append(statusBox(showRetries ? '这个时间范围还没有重读' : '这个时间范围还没有首读',
        showRetries ? '从首读记录进入专项训练，选择一个句段重读。' : '首读和重读按各自的录音日期显示。', 'book',
        link('去朗读训练', '#training', 'arrow', 'button primary')));
    } else {
      for (const item of records.slice(0, shown)) {
        const row = el('div', 'record-row');
        const glyph = el('span', 'record-icon');
        glyph.append(icon('file'));
        const identity = el('div', 'record-title');
        identity.append(el('strong', '', item.title), el('span', 'muted', '第 ' + item.version + ' 版 · ' + (showRetries ? '重读' : ({ word: '单词', segment: '句段', paragraph: '段落' }[item.first_kind] ?? '整篇') + '首读')
          + (item.retry_count ? ' · ' + item.retry_count + ' 次重读' : '') + (item.deleted ? ' · 文章已删除' : '')));
        if (item.r003) identity.append(el('strong', 'record-score',
          '正式综合分 ' + item.r003.overall.toFixed(2) + ' · ' + item.r003.engine));
        if (item.sentence_text) identity.append(el('span', 'retry-excerpt', item.sentence_text));
        if (!item.deleted) {
          const practiceHere = button(item.r003 ? '成绩与专项训练' : '专项训练', 'target', 'record-practice');
          practiceHere.onclick = () => openPractice(item.first_attempt_id ?? item.attempt_id);
          identity.append(practiceHere);
        }
        const timestamp = el('span', 'record-date', formatDate(item.created_at));
        const time = el('span', 'record-duration', duration(item.duration_seconds));
        const open = link(showRetries ? '查看重读' : '查看报告', routeFor('training', { article: item.article_id, attempt: item.attempt_id }), 'play');
        const controls = el('div', 'record-actions');
        const remove = button('删除', null, 'button slim clear-history delete-reading');
        remove.setAttribute('aria-label', '删除《' + item.title + '》' + formatDate(item.created_at) + (showRetries ? '的重读' : '的首读'));
        remove.disabled = clearing;
        remove.onclick = () => removeReading(item);
        controls.append(open, remove);
        row.append(glyph, identity, timestamp, time, controls);
        list.append(row);
      }
      if (records.length > shown) {
        const more = button('加载更早的记录', 'chevron');
        more.addEventListener('click', () => { shown += 12; render(); });
        list.append(more);
      }
    }
    body.replaceChildren(stats, trend(firsts, retries, dateRange === 'all' ? null : firstDay), list);
  }

  render();
  try {
    const [active, deleted] = await Promise.all([listArticles(), listDeletedArticles(true)]);
    articles = [...active, ...deleted];
    history = [];
    for (let index = 0; index < articles.length; index += 8) {
      const group = articles.slice(index, index + 8);
      const records = await Promise.all(group.map(async article => (await allHistory(article.article_id, true))
        .map(record => ({ ...record, deleted: Boolean(article.deleted) }))));
      history.push(...records.flat());
    }
    history.sort(recentFirst);
    selectedReading = history.find(row => row.attempt_id === route.attempt);
    if (root.isConnected) render();
  } catch (error) {
    if (root.isConnected) showError(body, error, reload);
  }
}
