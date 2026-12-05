import { allHistory, getArticle, listArticles } from './api.mjs';
import { formatDate, recentFirst, routeFor } from './model.mjs';
import { button, el, heading, icon, iconButton, link, select, showError, stat, statusBox } from './ui.mjs';

const favoriteKey = 'speakai.article-favorites.v1';

function readFavorites() {
  try { return new Set(JSON.parse(localStorage.getItem(favoriteKey) ?? '[]')); }
  catch { return new Set(); }
}

async function collectArticles() {
  const articles = await listArticles();
  const details = [];
  for (let position = 0; position < articles.length; position += 8) {
    const group = articles.slice(position, position + 8);
    const page = await Promise.all(group.map(async item => {
      const [article, history] = await Promise.all([getArticle(item.article_id, item.version_id), allHistory(item.article_id)]);
      return { ...article, history: history.sort(recentFirst) };
    }));
    details.push(...page);
  }
  return details;
}

export async function showLibrary(root, { openEditor, reload }) {
  const favorites = readFavorites();
  const layout = el('div', 'shell');
  const rail = el('aside', 'rail');
  const imported = button('导入文章', 'plus', 'button primary');
  imported.addEventListener('click', () => openEditor(null, 'library'));
  const list = el('div', 'rail-list');
  const filters = [['all', '全部文章', 'file'], ['recent', '已练习', 'clock'], ['saved', '收藏文章', 'star']];
  let filter = 'all';
  const filterButtons = filters.map(([value, label, glyph]) => {
    const control = button(label, glyph, 'rail-link');
    control.addEventListener('click', () => {
      filter = value;
      render();
    });
    list.append(control);
    return control;
  });
  rail.append(imported, el('h2', 'rail-heading', '文章筛选'), list);

  const content = el('div', 'workspace');
  const head = el('section', 'workspace-heading');
  const stats = el('div', 'stats library-stats');
  head.append(heading('文章库', '整理你的练习文章，随时继续朗读。'), stats);
  const toolbar = el('div', 'toolbar');
  const search = el('input');
  search.type = 'search';
  search.placeholder = '搜索文章标题或正文';
  search.setAttribute('aria-label', search.placeholder);
  const searchBox = el('div', 'search-box');
  searchBox.append(icon('search'), search);
  const ordering = select('文章排序', [['updated', '排序：最近更新'], ['practice', '排序：最近练习'], ['title', '排序：按标题']]);
  toolbar.append(searchBox, ordering);
  const grid = el('section', 'article-grid');
  grid.setAttribute('aria-label', '文章列表');
  const loading = el('p', 'panel notice', '正在读取文章…');
  loading.setAttribute('role', 'status');
  grid.append(loading);
  content.append(head, toolbar, grid);
  layout.append(rail, content);
  root.replaceChildren(layout);
  let articles;

  function card(article) {
    const item = el('article', 'panel article-card');
    const row = el('div', 'card-title');
    const name = el('h2', '', article.title);
    name.dir = 'auto';
    const favorite = iconButton(favorites.has(article.article_id) ? '取消收藏' : '收藏文章', 'star');
    favorite.setAttribute('aria-pressed', String(favorites.has(article.article_id)));
    favorite.addEventListener('click', () => {
      const selected = !favorites.delete(article.article_id);
      if (selected) favorites.add(article.article_id);
      try { localStorage.setItem(favoriteKey, JSON.stringify([...favorites])); }
      catch {
        if (selected) favorites.delete(article.article_id);
        else favorites.add(article.article_id);
        favorite.title = '浏览器无法保存收藏';
        return;
      }
      if (filter === 'saved' && !selected) {
        render();
        filterButtons[2].focus();
      } else {
        favorite.setAttribute('aria-pressed', String(selected));
        favorite.setAttribute('aria-label', selected ? '取消收藏' : '收藏文章');
        favorite.title = selected ? '取消收藏' : '收藏文章';
        renderStats();
      }
    });
    row.append(name, favorite);
    const hasHistory = article.history.length > 0;
    const details = el('div', 'article-meta');
    const badge = el('span', 'badge ' + (hasHistory ? 'complete' : ''), hasHistory ? '已练习' : '未开始');
    details.append(badge, el('span', '', article.segments.filter(part => part.kind === 'word').length + ' 词'),
      el('span', '', '第 ' + article.version + ' 版'));
    const excerpt = el('p', 'excerpt', article.body);
    excerpt.lang = 'en';
    const activity = el('p', 'activity', hasHistory ? article.history.length + ' 次首读 · ' + formatDate(article.history[0].created_at) : '还没有朗读记录');
    const actions = el('div', 'card-actions');
    const practice = link('开始练习', routeFor('training', { article: article.article_id }), 'play', 'button primary');
    const edit = button('查看与编辑', 'edit');
    edit.addEventListener('click', () => openEditor(article, 'library'));
    actions.append(practice, edit);
    item.append(row, details, excerpt, activity, actions);
    return item;
  }

  function renderStats() {
    stats.replaceChildren(
      stat('文章总数', articles.length, 'file'),
      stat('已练习', articles.filter(item => item.history.length).length, 'play', 'blue'),
      stat('收藏', articles.filter(item => favorites.has(item.article_id)).length, 'star'),
    );
  }

  const latest = item => Date.parse(item.history[0]?.created_at) || 0;
  function render() {
    filterButtons.forEach((control, index) => control.setAttribute('aria-pressed', String(filters[index][0] === filter)));
    if (!articles) return;
    renderStats();
    const term = search.value.trim().toLocaleLowerCase();
    const matching = articles.filter(article => {
      if (filter === 'saved' && !favorites.has(article.article_id)) return false;
      if (filter === 'recent' && !article.history.length) return false;
      return article.title.toLocaleLowerCase().includes(term) || article.body.toLocaleLowerCase().includes(term);
    });
    if (ordering.value === 'practice' || filter === 'recent' && ordering.value === 'updated') {
      matching.sort((a, b) => latest(b) - latest(a));
    }
    if (ordering.value === 'title') matching.sort((a, b) => a.title.localeCompare(b.title));
    grid.replaceChildren(...matching.map(card));
    if (matching.length) return;
    if (!articles.length) {
      const action = button('导入第一篇文章', 'plus', 'button primary');
      action.addEventListener('click', () => openEditor(null, 'library'));
      grid.append(statusBox('文章库还是空的', '导入文件或粘贴英文正文，开始第一次朗读。', 'book', action));
    } else if (term || filter === 'all') {
      grid.append(statusBox('没有匹配的文章', '可以试试其他标题或正文关键词。', 'search'));
    } else {
      grid.append(statusBox(filter === 'saved' ? '还没有收藏文章' : '还没有练习过的文章',
        filter === 'saved' ? '点击文章卡片上的星标即可收藏。' : '完成一次朗读后，文章会显示在这里。',
        filter === 'saved' ? 'star' : 'clock'));
    }
  }
  render();
  search.addEventListener('input', render);
  ordering.addEventListener('change', render);
  try {
    articles = await collectArticles();
    if (root.isConnected) render();
  } catch (error) {
    if (root.isConnected) showError(grid, error, reload);
  }
}
