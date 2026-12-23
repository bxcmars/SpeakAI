import {
  allHistory, deleteArticle, purgeArticles, getArticle, getFavorites, listArticles, listDeletedArticles, restoreArticle, saveFavorite,
} from './api.mjs';
import { formatDate, recentFirst, routeFor } from './model.mjs';
import { askConfirmation, button, el, heading, icon, iconButton, link, select, showError, stat, statusBox } from './ui.mjs';

const favoriteKey = 'speakai.article-favorites.v1';

function readFavorites() {
  try { return new Set(JSON.parse(localStorage.getItem(favoriteKey) ?? '[]')); }
  catch { return new Set(); }
}

async function collectArticles() {
  const lists = await Promise.all([listArticles(), listDeletedArticles()]);
  const articles = [...new Map(lists.flat().map(item => [item.article_id, item])).values()];
  const details = [];
  for (let position = 0; position < articles.length; position += 8) {
    const group = articles.slice(position, position + 8);
    const page = await Promise.all(group.map(async item => {
      const [article, history] = await Promise.all([getArticle(item.article_id, item.version_id), allHistory(item.article_id)]);
      return { ...article, history: history.sort(recentFirst) };
    }));
    details.push(...page);
  }
  return details.sort((left, right) => right.version_id - left.version_id);
}

export async function showLibrary(root, { openEditor, reload }) {
  let favorites = new Set();
  const layout = el('div', 'shell');
  const rail = el('aside', 'rail');
  const imported = button('导入文章', 'plus', 'button primary');
  imported.addEventListener('click', () => openEditor(null, 'library'));
  const list = el('div', 'rail-list');
  const filters = [['all', '全部文章', 'file'], ['recent', '已练习', 'clock'],
    ['saved', '收藏文章', 'star'], ['deleted', '已删除', 'close']];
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
  const emptyTrash = button('清空全部', null, 'button clear-history');
  emptyTrash.hidden = true;
  emptyTrash.onclick = () => purge();
  toolbar.append(searchBox, ordering, emptyTrash);
  const grid = el('section', 'article-grid');
  grid.setAttribute('aria-label', '文章列表');
  const feedback = el('p', 'muted');
  feedback.setAttribute('role', 'status');
  feedback.hidden = true;
  const loading = el('p', 'panel notice', '正在读取文章…');
  loading.setAttribute('role', 'status');
  grid.append(loading);
  content.append(head, toolbar, feedback, grid);
  layout.append(rail, content);
  root.replaceChildren(layout);
  let articles;
  const pending = new Set();

  const trash = () => articles.filter(item => item.deleted);
  async function purge(article) {
    if (pending.size) return;
    const targets = article ? [article] : trash();
    const label = article ? '《' + article.title + '》' : '「已删除」中的全部 ' + targets.length + ' 篇文章（含搜索未显示的文章）';
    if (!targets.length || !await askConfirmation('彻底删除文章？', '彻底删除', '彻底删除' + label + '？删除后无法恢复。已有学习记录、对应原文和录音仍保留。')) return;
    const ids = new Set(targets.map(item => item.article_id));
    for (const id of ids) pending.add(id);
    feedback.hidden = true;
    render();
    try {
      await purgeArticles([...ids], !article);
      articles = articles.filter(item => !ids.has(item.article_id));
      feedback.textContent = article ? '已彻底删除《' + article.title + '》。' : '已清空「已删除」。';
    } catch (error) {
      feedback.textContent = error.message;
    } finally {
      for (const id of ids) pending.delete(id);
      feedback.hidden = false;
      render();
    }
  }

  function deletionControl(article, card) {
    const restoring = article.deleted;
    const id = article.article_id;
    const control = restoring ? button('恢复文章', 'reset') : iconButton('删除文章', 'close');
    control.disabled = pending.has(id);
    control.addEventListener('click', async () => {
      if (pending.has(id) || (!restoring && !await askConfirmation('删除文章？', '移入已删除', `将《${article.title}》移入「已删除」？之后仍可恢复。`))) return;
      pending.add(id);
      control.disabled = true;
      feedback.hidden = true;
      try {
        const result = await (restoring ? restoreArticle(id) : deleteArticle(id));
        article.deleted = result.deleted;
        feedback.textContent = restoring ? `已恢复《${article.title}》。` : `已将《${article.title}》移入「已删除」。`;
      } catch (error) {
        const action = restoring ? '恢复' : '删除';
        feedback.textContent = `${action}《${article.title}》失败。${error.message}`;
      } finally {
        pending.delete(id);
        if (root.isConnected) {
          feedback.hidden = false;
          const refocus = card.contains(document.activeElement) || document.activeElement === document.body;
          render();
          if (refocus) filterButtons[filters.findIndex(([value]) => value === filter)].focus();
        }
      }
    });
    return control;
  }

  function favoriteControl(article) {
    const favorite = iconButton(favorites.has(article.article_id) ? '取消收藏' : '收藏文章', 'star');
    favorite.setAttribute('aria-pressed', String(favorites.has(article.article_id)));
    favorite.addEventListener('click', async () => {
      const selected = !favorites.has(article.article_id);
      favorite.disabled = true;
      try { favorites = new Set(await saveFavorite(article.article_id, selected)); }
      catch {
        favorite.title = '收藏保存失败，请重试';
        return;
      } finally { favorite.disabled = false; }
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
    return favorite;
  }

  function card(article) {
    const item = el('article', 'panel article-card');
    const row = el('div', 'card-title');
    const name = el('h2', '', article.title);
    name.dir = 'auto';
    row.append(name);
    const hasHistory = article.history.length > 0;
    const details = el('div', 'article-meta');
    const badge = el('span', 'badge ' + (hasHistory ? 'complete' : ''), hasHistory ? '已练习' : '未开始');
    details.append(badge, el('span', '', article.segments.filter(part => part.kind === 'word').length + ' 词'),
      el('span', '', '第 ' + article.version + ' 版'));
    const excerpt = el('p', 'excerpt', article.body);
    excerpt.lang = 'en';
    const activity = el('p', 'activity', hasHistory ? article.history.length + ' 次首读 · ' + formatDate(article.history[0].created_at) : '还没有朗读记录');
    const recent = article.history.find(item => item.version_id === article.version_id);
    if (recent && !article.deleted) {
      activity.append(link('回看上次朗读', routeFor('training', { article: article.article_id, attempt: recent.attempt_id }),
        'headphones', 'recent-reading'));
    }
    const actions = el('div', 'card-actions');
    const deletion = deletionControl(article, item);
    if (article.deleted) {
      const remove = button('彻底删除', null, 'button clear-history');
      remove.disabled = pending.size > 0;
      remove.onclick = () => purge(article);
      actions.append(deletion, remove);
    } else {
      name.style.marginRight = 'auto';
      row.append(favoriteControl(article), deletion);
      const practice = link('开始练习', routeFor('training', { article: article.article_id }), 'play', 'button primary');
      const edit = button('查看与编辑', 'edit');
      edit.addEventListener('click', () => openEditor(article, 'library'));
      actions.append(practice, edit);
    }
    item.append(row, details, excerpt, activity, actions);
    return item;
  }

  function renderStats() {
    const active = articles.filter(item => !item.deleted);
    stats.replaceChildren(
      stat('文章总数', active.length, 'file'),
      stat('已练习', active.filter(item => item.history.length).length, 'play', 'blue'),
      stat('收藏', active.filter(item => favorites.has(item.article_id)).length, 'star'),
    );
  }

  const latest = item => Date.parse(item.history[0]?.created_at) || 0;
  function render() {
    filterButtons.forEach((control, index) => control.setAttribute('aria-pressed', String(filters[index][0] === filter)));
    if (!articles) return;
    emptyTrash.hidden = filter !== 'deleted';
    emptyTrash.disabled = pending.size > 0 || !trash().length;
    renderStats();
    const term = search.value.trim().toLocaleLowerCase();
    const visible = articles.filter(article => Boolean(article.deleted) === (filter === 'deleted'));
    const matching = visible.filter(article => {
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
    if (filter === 'deleted' && !visible.length) {
      grid.append(statusBox('没有已删除的文章', '移入这里的文章可以恢复，也可以彻底删除。', 'close'));
    } else if (!visible.length) {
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
    const legacy = [...readFavorites()].filter(Number.isSafeInteger);
    articles = await collectArticles();
    favorites = new Set(await getFavorites(legacy));
    try { localStorage.removeItem(favoriteKey); } catch {}
    if (root.isConnected) render();
  } catch (error) {
    if (root.isConnected) showError(grid, error, reload);
  }
}
