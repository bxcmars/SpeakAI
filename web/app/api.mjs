import { uploadRecording } from '/recording-check/recording.mjs';

async function request(path, options) {
  const response = await fetch(path, options);
  if (response.ok) return response.json();
  const data = await response.json().catch(() => null);
  const detail = typeof data?.detail === 'string' ? data.detail : '请稍后重试。';
  throw new Error(response.status >= 500 ? '服务暂时未能完成操作，请稍后重试。' : detail);
}

const articlePath = id => '/api/articles/' + encodeURIComponent(id);
const attemptPath = id => '/api/attempts/' + encodeURIComponent(id);

export const listArticles = () => request('/api/articles');
export const getArticle = (id, version) => request(articlePath(id) + (version == null ? '' : '?version_id=' + encodeURIComponent(version)));
export const getAttempt = id => request(attemptPath(id));
export const getRetries = id => request(attemptPath(id) + '/retries');

export function saveArticle(articleId, title, body) {
  return request(articleId ? articlePath(articleId) + '/versions' : '/api/articles', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title, body }),
  });
}

export function previewImport(file) {
  const form = new FormData();
  form.set('file', file);
  return request('/api/imports', { method: 'POST', body: form });
}

export function demoUrl(article, segment) {
  return articlePath(article.article_id) + '/versions/' + article.version_id + '/retry-segments/' + segment.id + '/demo';
}

export function getDemoTrack(article, segment, { signal, timings = true }) {
  return request(demoUrl(article, segment) + '-track' + (timings ? '' : '?timings=false'), { signal });
}

export function submitRecording(file, target) {
  return uploadRecording(file, target, async (path, options) => {
    const response = await fetch(path, options);
    if (response.status === 503) throw new Error('本机语音评测尚未就绪。请检查本机语音资源和运行环境，再提交当前录音。');
    if (response.status >= 500) throw new Error('暂时无法分析这段录音，录音仍可试听，请重试。');
    return response;
  });
}

export function getHistoryPage(id, before) {
  return request(articlePath(id) + '/history' + (before == null ? '' : '?before=' + encodeURIComponent(before)));
}

export async function allHistory(articleId) {
  const history = [];
  let before;
  do {
    const page = await getHistoryPage(articleId, before);
    history.push(...page.attempts.map(attempt => ({ ...attempt, article_id: articleId })));
    before = page.next_before;
  } while (before != null);
  return history;
}

export function compareReadings(articleId, baselineId, candidateId) {
  const query = new URLSearchParams({ baseline_id: baselineId, candidate_id: candidateId });
  return request(articlePath(articleId) + '/history/compare?' + query);
}
