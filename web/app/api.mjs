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

export const deleteAttempt = (id, retryIds) => save(attemptPath(id), retryIds, 'DELETE');
export const clearHistory = ids => save('/api/learning-activity', ids, 'DELETE');
export const getActivity = () => request('/api/learning-activity');
export const listArticles = () => request('/api/articles');
export const listDeletedArticles = (history = false) =>
  request('/api/articles?deleted=true' + (history ? '&include_history=true' : ''));
export const purgeArticles = (ids, all) => save('/api/article-trash?all_deleted=' + all, ids, 'DELETE');
export const getArticle = (id, version) => request(articlePath(id) + (version == null ? '' : '?version_id=' + encodeURIComponent(version)));
export const getAttempt = id => request(attemptPath(id));
export const getRetries = id => request(attemptPath(id) + '/retries');
export const deleteArticle = id => request(articlePath(id), { method: 'DELETE' });
export const restoreArticle = id => request(articlePath(id) + '/restore', { method: 'POST' });
export const getPronunciation = (id, signal) => request(attemptPath(id) + '/pronunciation', { signal });
export const analyzePronunciation = (id, signal) => request(attemptPath(id) + '/pronunciation', { method: 'POST', signal });

export function getInsights(id, version, signal, firstId) {
  const query = new URLSearchParams();
  if (version) query.set('version_id', version);
  if (firstId) query.set('first_attempt_id', firstId);
  return request(articlePath(id) + '/insights?' + query, { signal });
}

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

function demoPath(article, item, collection) {
  return articlePath(article.article_id) + '/versions/' + article.version_id + '/' + collection + '/' + item.id + '/demo';
}

function voiceQuery(voice, timings = true) {
  const query = new URLSearchParams();
  if (voice !== 'american') query.set('voice', voice);
  if (!timings) query.set('timings', 'false');
  return query.size ? '?' + query : '';
}

export function demoUrl(article, segment, voice = 'american') {
  return demoSegmentPath(article, segment) + voiceQuery(voice);
}

function demoSegmentPath(article, segment) {
  return demoPath(article, segment, segment.kind === 'sentence' ? 'sentences' : 'retry-segments');
}

export function wordDemoUrl(article, word, voice = 'american') {
  return demoPath(article, word, 'words') + voiceQuery(voice);
}

export function getDemoTrack(article, segment, { signal, timings = true, voice = 'american' }) {
  return request(demoSegmentPath(article, segment) + '-track' + voiceQuery(voice, timings), { signal });
}

export function submitRecording(file, target, onStage) {
  return uploadRecording(file, target, async (path, options) => {
    const token = globalThis.crypto?.randomUUID?.();
    const controller = new AbortController();
    let timer;
    async function poll() {
      try {
        const response = await fetch('/api/reading-progress/' + token, { signal: controller.signal });
        const { stage } = await response.json();
        if (!controller.signal.aborted && stage) onStage(stage);
      } catch { /* A missing progress response must not interrupt the upload. */ }
      if (!controller.signal.aborted) timer = setTimeout(poll, 300);
    }
    let response;
    try {
      if (token && onStage) {
        options.headers = { 'X-Reading-Token': token };
        timer = setTimeout(poll, 100);
      }
      response = await fetch(path, options);
    } finally {
      clearTimeout(timer);
      controller.abort();
    }
    if (response.status === 503) throw new Error('本机语音评测尚未就绪。请检查本机语音资源和运行环境，再提交当前录音。');
    if (response.status >= 500) throw new Error('暂时无法分析这段录音，录音仍可试听，请重试。');
    return response;
  });
}

export function getHistoryPage(id, before, includeRetries = false) {
  const query = new URLSearchParams();
  if (before != null) query.set('before', before);
  if (includeRetries) query.set('include_retries', 'true');
  return request(articlePath(id) + '/history' + (query.size ? '?' + query : ''));
}

export async function allHistory(articleId, includeRetries = false) {
  const history = [];
  let before;
  do {
    const page = await getHistoryPage(articleId, before, includeRetries);
    history.push(...page.attempts.map(attempt => ({ ...attempt, article_id: articleId })));
    before = page.next_before;
  } while (before != null);
  return history;
}

export function compareReadings(articleId, baselineId, candidateId) {
  const query = new URLSearchParams({ baseline_id: baselineId, candidate_id: candidateId });
  return request(articlePath(articleId) + '/history/compare?' + query);
}

function save(path, body, method = 'PUT') {
  return request(path, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}
export const getFavorites = legacy => save('/api/favorites', legacy, 'POST');
export const saveFavorite = (id, selected) => save(articlePath(id) + '/favorite', { selected });
export const getReviewWords = () => request('/api/review-words', { method: 'POST' });
export const saveWord = (word, status) => save('/api/review-words/' + encodeURIComponent(word), { status });
export const saveTask = (task, field, selected, legacy = false) => save(
  '/api/tasks/' + encodeURIComponent(task.attempt_id) + '/' + task.segment_id + '/' + field + (legacy ? '?legacy=true' : ''), { selected });

export const markMisrecognition = (attempt, id, selected) =>
  save(attemptPath(attempt) + '/findings/' + id + '/misrecognition', { selected });
export const r003Score = (id, official, signal) => request(attemptPath(id) + '/r003' +
  (official == null ? '' : '?official=' + official), {method: official == null ? 'GET' : 'POST', signal});

export const reviewIntegrity = (id, signal) =>
  request(attemptPath(id) + '/r003?review=true', {method:'POST', signal});

export const previewTranscript = (id, signal) =>
  request(attemptPath(id) + '/transcript-preview', {method:'POST', signal});
