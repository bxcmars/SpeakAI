import { getInsights } from './api.mjs';
import { formatDate, localDay, routeFor } from './model.mjs';
import { button, el, link, panel, select } from './ui.mjs';

const names = {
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
  const ceiling = scoreMetrics.has(key) ? 100 : Math.max(1, ...points.map(point => point[key]));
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

export function insightsPanel(articles, history, dateRange) {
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
  const historyView = el('div', 'insight-history');
  chooser.append(article, version);
  result.append(chooser, queue, historyView);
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

  async function load() {
    request?.abort();
    const controller = new AbortController();
    request = controller;
    latest = null;
    const selected = articles.find(item => String(item.article_id) === article.value);
    queue.replaceChildren(el('p', 'muted', '正在读取该版本的练习…'));
    historyView.replaceChildren();
    try {
      const info = await getInsights(article.value, version.value, controller.signal);
      if (controller.signal.aborted || !result.isConnected) return;
      latest = info;
      queue.replaceChildren(el('h3', '', '建议优先重读'));
      if (!latest.recommendations.length) queue.append(el('p', 'muted', selected?.deleted
        ? '恢复文章后即可继续专项练习。' : '这个版本目前没有建议重读的句段。'));
      for (const suggestion of latest.recommendations) {
        const row = el('div', 'finding');
        const words = Array.from(new Set(suggestion.issues.map(issue => names[issue.kind])));
        row.append(el('strong', '', suggestion.text), el('p', '', words.join('、')));
        row.append(link('练习这个句段', routeFor('training', {
          article: suggestion.article_id, attempt: suggestion.attempt_id, segment: suggestion.segment_id,
        }), 'play', 'button secondary slim'));
        queue.append(row);
      }
      updateHistory();
    } catch (error) {
      if (controller.signal.aborted || !result.isConnected) return;
      const retry = button('重试', 'reset');
      retry.addEventListener('click', load);
      queue.replaceChildren(el('p', 'muted', error.message), retry);
    }
  }

  article.addEventListener('change', () => { updateVersions(); load(); });
  version.addEventListener('change', load);
  metric.addEventListener('change', updateHistory);
  updateVersions();
  load();
  return result;
}
