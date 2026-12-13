import { getReviewWords, saveWord } from './api.mjs';
import { names } from './insights.mjs';
import { formatDate, routeFor } from './model.mjs';
import { button, el, link, panel, select } from './ui.mjs';

const statuses = [['review', '待复习'], ['focus', '重点练习'], ['mastered', '已掌握']];
const changes = {
  matched: '重读已匹配', suspected_omission: '重读疑似漏读', unconfirmed: '无法确认', pending: '尚未重读',
};

function exercise(item) {
  return link('练习这个句段', routeFor('training', {
    article: item.article_id, attempt: item.attempt_id, segment: item.segment_id,
  }), 'play', 'button secondary slim');
}

function breakdown(title, entries) {
  const row = el('div', 'bank-line');
  row.append(el('strong', '', title));
  for (const [label, count] of entries) row.append(el('span', 'bank-tag', label + ' ' + count));
  return row;
}

export function wordBankPanel(resume) {
  const root = panel('个人薄弱词库', 'book');
  root.id = 'word-bank';
  const tasks = el('div', 'bank-tasks');
  const content = el('div');
  const feedback = el('div', 'muted');
  feedback.setAttribute('role', 'status');
  root.append(el('p', 'muted', '汇总未删除文章的全部首读，不受日期筛选影响。疑似问题请先核听，掌握状态由你标记。'),
    tasks, feedback, content);
  const search = el('input');
  search.type = 'search';
  search.placeholder = '搜索单词';
  search.setAttribute('aria-label', '搜索薄弱词');
  const filter = select('按复习状态筛选', [['all', '全部'], ...statuses]);
  const list = el('div');
  const player = el('audio');
  player.controls = true;
  player.addEventListener('error', () => { feedback.textContent = '无法播放片段，请打开原朗读查看。'; });
  let words = [];
  let limit = 8;
  function render() {
    player.pause();
    list.replaceChildren();
    for (const option of filter.options) {
      const all = option.value === 'all';
      const label = all ? '全部' : statuses.find(([key]) => key === option.value)[1];
      option.textContent = label + ' · ' + words.filter(w => all || w.status === option.value).length;
    }
    const query = search.value.trim().toLowerCase().replaceAll('’', "'");
    const visible = words.filter(w => (filter.value === 'all' || w.status === filter.value) && w.word.includes(query));
    if (!visible.length) list.append(el('p', 'muted', '没有符合条件的单词。'));
    for (const word of visible.slice(0, limit)) {
      const row = el('div', 'bank-row');
      const details = el('details');
      const summary = el('summary');
      const articles = new Set(word.examples.map(e => e.article_id));
      summary.append(el('strong', '', word.word), el('span', 'muted', word.examples.length + ' 处 · ' + articles.size + ' 篇'));
      details.append(summary);
      details.addEventListener('toggle', () => {
        if (!details.open) {
          if (details.contains(player)) player.pause();
          return;
        }
        if (details.children.length > 1) return;
        for (const e of word.examples) {
          const example = el('div', 'bank-example');
          const change = e.kind === 'suspected_repetition' ? '仅供核听' : changes[e.change];
          example.append(el('strong', '', e.title + ' · 第 ' + e.version + ' 版'),
            el('div', 'muted', [e.created_at && formatDate(e.created_at), names[e.kind], change].filter(Boolean).join(' · ')),
            el('p', '', e.text));
          const actions = el('div', 'bank-line');
          for (const [label, url] of [['首读原声', e.audio], ['重读原声', e.retry_audio]]) {
            if (!url) continue;
            const play = button(label, 'volume', 'button secondary slim');
            play.onclick = () => {
              example.append(player);
              player.src = url;
              player.play().catch(() => {});
            };
            actions.append(play);
          }
          actions.append(exercise(e));
          if (e.retry_id) actions.append(link('查看重读', routeFor('training', {
            article: e.article_id, attempt: e.retry_id,
          }), 'play', 'button secondary slim'));
          example.append(actions);
          details.append(example);
        }
      });
      const status = select(word.word + ' 复习状态', statuses);
      status.value = word.status;
      status.onchange = async () => {
        status.disabled = true;
        try {
          const saved = await saveWord(word.word, status.value);
          word.status = saved.status;
          feedback.textContent = word.word + ' 已保存为“' + status.selectedOptions[0].text + '”';
          render();
        } catch {
          status.value = word.status;
          feedback.textContent = '未能保存复习状态，请重试。';
        } finally { status.disabled = false; }
      };
      row.append(details, status);
      list.append(row);
    }
    if (visible.length > limit) {
      const more = button('显示更多单词', null, 'button secondary slim');
      more.onclick = () => { limit += 8; render(); };
      list.append(more);
    }
  }
  search.oninput = filter.onchange = () => { limit = 8; render(); };
  let sequence = 0;
  root.refreshMarks = async () => {
    const current = ++sequence;
    try {
      const data = await getReviewWords();
      if (sequence !== current) return;
      tasks.replaceChildren();
      for (const skipped of [false, true]) {
        const marked = data.tasks.filter(task => task.skipped === skipped);
        if (!marked.length) continue;
        const group = el('details');
        group.append(el('summary', '', (skipped ? '已跳过' : '重点练习') + ' · ' + marked.length + ' 个句段'));
        for (const task of marked) {
          const line = el('div', 'bank-line');
          const locate = button('回到专项训练', 'target', 'button secondary slim');
          locate.onclick = () => resume(task);
          line.append(el('span', '', task.title + ' · ' + task.text), locate);
          if (!skipped) line.append(exercise(task));
          group.append(line);
        }
        tasks.append(group);
      }
      if (content.childElementCount) return;
      words = data.words;
      const kinds = Object.entries(data.counts).sort((a, b) => b[1] - a[1]).map(([k, n]) => [names[k], n]);
      if (kinds.length) content.append(breakdown('高频提示', kinds));
      if (Object.keys(data.changes).length) content.append(
        breakdown('首读 → 最近一次重读', Object.entries(changes).map(([k, label]) => [label, data.changes[k] || 0])),
        el('p', 'muted', '只比较同一首读中疑似漏读、替换和时间需核听的原词位置。识别匹配不代表发音正确。'));
      if (!words.length) {
        content.append(el('p', 'muted', '暂无可定位的薄弱词。完成朗读后，有原词位置的提示会出现在这里。'));
        return;
      }
      const controls = el('div', 'bank-line');
      controls.append(search, filter, el('span', 'muted', '按首读提示次数排序 · 展开核听'));
      content.append(controls, list);
      render();
    } catch { feedback.textContent = '词库加载失败，请重新打开学习记录。'; }
  };
  root.refreshMarks();
  return root;
}
