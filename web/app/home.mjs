import { listArticles, getActivity, getReviewWords } from './api.mjs';
import { lastDemo, learningSummary, nextReview } from './activity.mjs';
import { duration, formatDate, localDay, routeFor } from './model.mjs';
import { button, el, heading, icon, link, panel, select, showError, stat } from './ui.mjs';

const training = values => routeFor('training', values);
const dayLabel = date => date.toLocaleDateString('zh-CN', { month: 'long', day: 'numeric', weekday: 'long' });

function calendar({ days, today }, now) {
  const box = panel('学习日历', 'clock');
  const controls = el('div', 'month-switch');
  const previous = button('上月', null, 'button quiet slim');
  const next = button('下月', null, 'button quiet slim');
  const month = el('strong');
  controls.append(previous, month, next);
  const grid = el('div', 'month-grid');
  const details = el('div', 'day-activity');
  details.setAttribute('aria-live', 'polite');
  box.append(controls, grid, el('p', 'calendar-key', '每日录音次数 · 浅紫 1 次 · 中紫 2–3 次 · 深紫 4 次以上'), details);
  let selected = new Date(now);
  function showDay() {
    const key = localDay(selected);
    for (const node of grid.querySelectorAll('button')) node.setAttribute('aria-pressed', String(node.dataset.day === key));
    const entries = days.get(key) ?? [];
    details.replaceChildren(el('strong', '', dayLabel(selected) + ' · ' + entries.length + ' 次'));
    if (!entries.length) details.append(el('p', 'muted', key === today ? '完成录音并提交后，今天的练习会显示在这里。' : '这一天没有保存的练习。'));
    for (const row of entries) {
      const item = link('', training({ attempt: row.attempt_id }), null, 'day-entry');
      item.append(el('span', '', row.title + (row.deleted ? '（已删除）' : '')),
        el('span', 'muted', new Date(row.created_at).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' }) + ' · ' + (row.first_attempt_id ? '重读' : '首读') + ' · ' + duration(row.duration_seconds)),
        icon('chevron'));
      details.append(item);
    }
  }
  function render() {
    const year = selected.getFullYear();
    const m = selected.getMonth();
    month.textContent = year + ' 年 ' + (m + 1) + ' 月';
    next.disabled = year === now.getFullYear() && m === now.getMonth();
    grid.replaceChildren(...Array.from('一二三四五六日', d => el('span', 'muted', d)));
    const count = new Date(year, m + 1, 0).getDate();
    for (let i = 1; i <= count; i++) {
      const date = new Date(year, m, i);
      const key = localDay(date);
      const times = days.get(key)?.length ?? 0;
      const cell = button(String(i), null, times ? 'practiced' : 'rest-day');
      if (i === 1) cell.style.gridColumnStart = String((date.getDay() + 6) % 7 + 1);
      cell.disabled = key > today;
      cell.dataset.day = key;
      if (times) cell.dataset.volume = times >= 4 ? 'high' : times >= 2 ? 'medium' : 'low';
      if (key === today) cell.setAttribute('aria-current', 'date');
      cell.setAttribute('aria-label', dayLabel(date) + '，练习 ' + times + ' 次');
      cell.onclick = () => { selected = date; showDay(); };
      grid.append(cell);
    }
    showDay();
  }
  function move(delta) {
    selected = new Date(selected.getFullYear(), selected.getMonth() + delta, 1);
    if (selected.getMonth() === now.getMonth() && selected.getFullYear() === now.getFullYear()) selected = new Date(now);
    render();
  }
  previous.onclick = () => move(-1);
  next.onclick = () => move(1);
  render();
  return box;
}

export async function showHome(root, { openEditor, reload }) {
  const page = el('div', 'home-page');
  const now = new Date();
  const top = el('div', 'workspace-heading');
  top.append(heading('个人口语练习', now.getFullYear() + '年' + dayLabel(now)),
    link('查看学习记录', '#records', 'chart'));
  const pending = el('p', 'panel notice', '正在读取本机练习记录…');
  pending.setAttribute('role', 'status');
  page.append(top, pending);
  root.replaceChildren(page);
  let articles, activity;
  try {
    [articles, activity] = await Promise.all([listArticles(), getActivity()]);
  } catch (error) {
    if (root.isConnected) showError(pending, error, reload);
    return;
  }
  if (!root.isConnected) return;
  const summary = learningSummary(activity);
  const { week, latest, read, first, completed } = summary;
  const layout = el('div', 'home-layout');
  const left = el('div', 'home-main');
  const tasks = panel('今日任务', 'target');
  tasks.classList.add('today-plan');
  const progress = el('span', 'task-count', (completed ? 2 : Number(read)) + ' / 2 已完成');
  tasks.querySelector('h2').append(progress);
  const start = button(articles.length ? '导入新文章' : '导入第一篇文章', 'plus', 'button ' + (articles.length ? 'secondary' : 'primary'));
  start.onclick = () => openEditor(null, 'home');
  const choice = select('选择录音文章', articles.map(a => [a.article_id, a.title]));
  if (latest && articles.some(a => a.article_id === latest.article_id)) choice.value = String(latest.article_id);
  const quick = link('快捷录音', '#training', 'mic', 'button primary quick-record');
  choice.onchange = () => { quick.href = training({ article: choice.value, action: 'record' }); };
  choice.onchange();
  function step(n, label, hint, done) {
    const row = el('div', 'daily-step' + (done ? ' done' : ''));
    const marker = el('span', 'step-number', done ? '' : n);
    if (done) marker.append(icon('check'));
    const copy = el('div');
    copy.append(el('strong', '', label), el('p', 'muted', hint));
    row.append(marker, copy);
    tasks.append(row);
    return row;
  }
  step(1, '完成一次整篇首读', read ? '已保存今天的首读。' : articles.length
    ? '选好文章，点击快捷录音。读完后结束录音并提交评测。'
    : '导入或粘贴英文短文，保存后可先听示范，再开始录音。', read);
  const second = step(2, '重读其中一个句段', completed ? '两轮录音已保存，可以回听对比。'
    : read && !first ? '今天的首读文章已删除，恢复文章或开始新的首读即可继续。'
    : '在首读结果中选择一句，点击“开始重读”，再次录音并提交。', completed);
  if (first && !completed) second.append(link('选择重读句段', training({ attempt: first.attempt_id, action: 'retry' }), 'reset', 'button secondary slim today-retry'));
  const actions = el('div', 'quick-actions');
  if (articles.length) actions.append(choice, quick);
  actions.append(start);
  tasks.append(actions);
  if (!articles.length) {
    const sample = button('试用示例短文', 'book', 'button secondary sample-article');
    sample.onclick = () => openEditor(null, 'home', {
      title: 'The Reading Habit', body: 'I usually read aloud after class.\n\nIt helps me notice the words I miss.',
    });
    actions.append(sample);
  }
  left.append(tasks);
  if (latest) getReviewWords().then(data => {
    const review = nextReview(data);
    if (!review || !tasks.isConnected) return;
    const { word, status, example } = review;
    const row = el('div', 'resume-row review-today');
    const copy = el('div');
    copy.append(el('strong', '', (status === 'focus' ? '重点复习' : '建议核听') + ' · ' + word),
      el('p', 'muted', example.title + ' · 先核听原声，再决定是否重练。'));
    row.append(copy, link('复习这一句', training({ attempt: example.attempt_id, segment: example.segment_id }),
      'headphones', 'button secondary slim'));
    tasks.append(row);
  }).catch(() => tasks.append(el('p', 'muted', '暂时无法读取薄弱词，仍可进行朗读。')));
  const saved = lastDemo();
  const listening = articles.find(a => a.article_id === saved?.article && a.version_id === saved.version);
  if (listening) {
    const row = el('div', 'resume-row');
    const copy = el('div');
    copy.append(el('strong', '', listening.title), el('p', 'muted', '上次示范 · ' + saved.label));
    row.append(copy, link('继续跟读', training({ article: listening.article_id, action: 'listen' }),
      'headphones', 'button secondary slim resume-demo'));
    const session = panel('继续上次跟读', 'headphones');
    session.append(row);
    left.append(session);
  }
  if (latest) {
    const resume = panel('继续上次练习', 'headphones');
    const line = el('div', 'resume-row');
    const copy = el('div');
    copy.append(el('strong', '', latest.title), el('p', 'muted', formatDate(latest.created_at) +
      ' · 第 ' + latest.version + ' 版 · ' + (latest.first_attempt_id ? '重读' : '首读') + ' · ' + duration(latest.duration_seconds)));
    line.append(copy, link('继续练习', training({ attempt: latest.attempt_id, segment: latest.segment_id,
      sentence: latest.segment_id == null ? latest.sentence_id : null }), 'play', 'button secondary resume-practice'));
    resume.append(line);
    left.append(resume);
  }
  const overview = panel('本周训练概览', 'chart');
  const stats = el('div', 'stats');
  stats.append(stat('练习天数', week.days + ' 天', 'book'), stat('朗读时长', duration(week.seconds), 'clock', 'green'),
    stat('首读 / 重读', week.first + ' / ' + week.retries + ' 次', 'mic', 'blue'));
  overview.append(stats, el('p', 'muted', '周一至今天 · 仅统计已保存的录音'));
  left.append(overview);
  layout.append(left, calendar(summary, now));
  pending.replaceWith(layout);
}
