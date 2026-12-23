import { startRecording, uploadRecording } from './recording.mjs';

const byId = id => document.getElementById(id);
const form = byId('article-form');
const documentForm = byId('document-form');
const documentFile = byId('document-file');
const existingArticle = byId('existing-article');
const demoSentence = byId('demo-sentence');
const retrySentence = byId('retry-sentence');
const demo = byId('demo');
const preview = byId('preview');
const readingDate = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'short', timeStyle: 'medium' });
const comparisonForm = byId('practice-comparison');
const comparisonResult = byId('practice-comparison-result');
const baselineSelect = byId('comparison-baseline');
const candidateSelect = byId('comparison-candidate');
let article;
let first;
let retries = [];
let target;
let capture;
let draft;
let previewUrl;
let previousEditor;
let practiceHistory;
let pending = false;

function say(message) {
  byId('status').textContent = message;
}

function updateControls() {
  const locked = pending || Boolean(capture || draft);
  const isRetry = Boolean(target?.firstAttemptId);
  for (const input of form.elements) input.disabled = locked;
  documentFile.disabled = locked;
  byId('preview-document').disabled = locked || !documentFile.files.length;
  byId('discard-document').hidden = !previousEditor;
  byId('discard-document').disabled = locked;
  byId('document-hint').hidden = !previousEditor;
  existingArticle.disabled = locked;
  byId('open-article').disabled = locked || !existingArticle.value;
  const historyLocked = locked || Boolean(previousEditor);
  byId('open-practice-history').disabled = historyLocked || !existingArticle.value;
  byId('practice-history').hidden = !practiceHistory || Boolean(previousEditor);
  byId('more-practice-history').hidden = practiceHistory?.nextBefore == null;
  byId('more-practice-history').disabled = historyLocked;
  comparisonForm.hidden = baselineSelect.options.length < 3;
  baselineSelect.disabled = candidateSelect.disabled = historyLocked;
  byId('compare-practice').disabled = historyLocked || !baselineSelect.value || !candidateSelect.value
    || baselineSelect.value === candidateSelect.value;
  for (const link of byId('practice-history').querySelectorAll('a')) {
    link.tabIndex = historyLocked ? -1 : 0;
    link.setAttribute('aria-disabled', String(historyLocked));
  }
  for (const button of comparisonResult.querySelectorAll('button')) button.disabled = historyLocked;
  demoSentence.disabled = locked || isRetry;
  retrySentence.disabled = locked;
  byId('choose-retry').disabled = locked || Boolean(previousEditor) || !first || !retrySentence.value;
  for (const button of document.querySelectorAll('#first-report button, #retry-reports button')) button.disabled = locked;
  byId('record').disabled = locked || Boolean(previousEditor) || !target;
  byId('record').textContent = isRetry ? '开始重读录音' : '开始录音';
  byId('return-first').hidden = !isRetry;
  byId('return-first').disabled = locked;
  byId('stop').disabled = !capture || capture.state === 'inactive';
  byId('pause').disabled = byId('stop').disabled;
  byId('pause').textContent = capture?.state === 'paused' ? '继续' : '暂停';
  byId('submit').disabled = pending || !draft;
  byId('submit').textContent = isRetry ? '提交重读录音' : '提交录音';
  byId('discard').disabled = pending || !draft;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : `请求失败（${response.status}）。`);
  return result;
}

function selectTarget(segment) {
  target = segment
    ? { firstAttemptId: first.attempt_id, retrySegmentId: segment.id }
    : { articleId: article.article_id, versionId: article.version_id };
  byId('target-title').textContent = segment ? '重读目标句子' : '整篇首读';
  byId('target-text').textContent = segment?.text ?? article.body;
  if (segment) {
    demoSentence.value = String(segment.id);
    retrySentence.value = String(segment.id);
  }
  changeDemo();
  updateControls();
}

function changeDemo() {
  demo.pause();
  if (demoSentence.value) {
    demo.src = `/api/articles/${article.article_id}/versions/${article.version_id}/retry-segments/${demoSentence.value}/demo`;
  } else {
    demo.removeAttribute('src');
  }
}

function setArticle(version) {
  article = version;
  form.elements.title.value = version.title;
  form.elements.body.value = version.body;
  for (const select of [demoSentence, retrySentence]) {
    select.replaceChildren(...version.retry_segments.map(segment => new Option(segment.text, segment.id)));
  }
  byId('recording-panel').hidden = false;
  selectTarget();
}

function rememberReading() {
  const url = new URL(location.href);
  url.searchParams.set('article_id', article.article_id);
  url.searchParams.set('version_id', article.version_id);
  if (first) url.searchParams.set('first_attempt_id', first.attempt_id);
  else url.searchParams.delete('first_attempt_id');
  if (target?.firstAttemptId) url.searchParams.set('retry_segment_id', target.retrySegmentId);
  else url.searchParams.delete('retry_segment_id');
  history.replaceState(null, '', url);
}

function putArticleInList(version) {
  const value = `${version.article_id}:${version.version_id}`;
  if ([...existingArticle.options].some(option => option.value === value)) return;
  const option = document.createElement('option');
  option.value = value;
  option.textContent = `${version.title}（第 ${version.version} 版）`;
  existingArticle.append(option);
}

function clearPracticeHistory() {
  practiceHistory = undefined;
  clearPracticeComparison();
  const url = new URL(location.href);
  if (url.searchParams.has('history_article_id')) {
    url.searchParams.delete('history_article_id');
    history.replaceState(null, '', url);
  }
}

function openArticle(version) {
  previousEditor = undefined;
  clearPracticeHistory();
  documentFile.value = '';
  first = undefined;
  retries = [];
  setArticle(version);
  putArticleInList(version);
  existingArticle.value = `${version.article_id}:${version.version_id}`;
  rememberReading();
  showReports();
  say('文章已打开。可以播放首句示范或开始首读。');
}

function line(parent, name, text) {
  const element = document.createElement(name);
  element.textContent = text;
  parent.append(element);
  return element;
}

function appendPracticeReading(parent, articleId, reading) {
  const item = document.createElement('li');
  const url = new URL(location.pathname, location.origin);
  url.searchParams.set('article_id', articleId);
  url.searchParams.set('version_id', reading.version_id);
  url.searchParams.set('first_attempt_id', reading.attempt_id);
  const time = Date.parse(reading.created_at);
  const title = `${reading.title}（第 ${reading.version} 版）`;
  const linkText = Number.isFinite(time) ? `${title} · ${readingDate.format(time)}` : title;
  const link = line(item, 'a', linkText);
  link.href = url.href;
  const details = [];
  if (Number.isFinite(reading.duration_seconds)) details.push(`首读 ${reading.duration_seconds.toFixed(1)} 秒`);
  details.push(`重读 ${reading.retry_count} 次`);
  const order = parent.childElementCount + 1;
  link.setAttribute('aria-label', `打开第 ${order} 条首读，${[linkText, ...details].join('，')}`);
  item.append(` · ${details.join(' · ')}`);
  parent.append(item);
  for (const select of [baselineSelect, candidateSelect]) {
    select.add(new Option(`第 ${order} 条 · ${linkText}`, reading.attempt_id));
  }
}

async function loadPracticeHistory(more = false) {
  const [articleId] = existingArticle.value.split(':');
  if (pending || capture || draft || previousEditor || !articleId) return;
  if (more && (practiceHistory?.articleId !== articleId || practiceHistory.nextBefore == null)) return;
  const list = byId('practice-history-list');
  const message = byId('practice-history-message');
  if (!more) {
    practiceHistory = { articleId, nextBefore: null };
    list.replaceChildren();
    baselineSelect.options.length = candidateSelect.options.length = 1;
    clearPracticeComparison();
    const url = new URL(location.href);
    url.searchParams.set('history_article_id', articleId);
    history.replaceState(null, '', url);
  }
  pending = true;
  updateControls();
  message.hidden = false;
  message.textContent = '正在读取练习历史。';
  try {
    const path = `/api/articles/${encodeURIComponent(articleId)}/history`;
    const before = more ? `?before=${practiceHistory.nextBefore}` : '';
    const page = await api(path + before);
    for (const reading of page.attempts) appendPracticeReading(list, articleId, reading);
    practiceHistory.nextBefore = page.next_before;
    message.hidden = list.childElementCount > 0;
    message.textContent = message.hidden ? '' : '这篇文章还没有已保存的首读。';
  } catch (error) {
    message.textContent = error.message;
  } finally {
    pending = false;
    updateControls();
  }
}

function clearPracticeComparison() {
  for (const player of comparisonResult.querySelectorAll('audio')) player.pause();
  comparisonResult.replaceChildren();
  comparisonResult.hidden = true;
}

function showPracticeComparison(result) {
  comparisonResult.replaceChildren();
  if (!result.comparable) {
    const messages = {
      scope: '请选择两次独立的整篇首读。',
      version: '两次首读使用了不同文章版本。请选择同一版本的两次首读。',
      assessment: '评测版本不同或缺少记录。请选择相同评测版本的首读。',
      model: '识别模型或配置记录不同。请选择识别配置一致的首读。',
      model_unknown: '有首读缺少完整的识别配置记录。请选择两条配置齐全的首读。',
    };
    line(comparisonResult, 'p', messages[result.reason]);
    return;
  }

  const table = document.createElement('table');
  line(table, 'caption', '整篇首读对比');
  const header = table.createTHead().insertRow();
  for (const label of ['指标', '基准首读', '对照首读']) line(header, 'th', label).scope = 'col';
  const body = table.createTBody();
  for (const [key, label, precision] of [
    ['duration_seconds', '录音时长（秒）', 1], ['recognized_words', '识别词数', 0],
    ['recognized_wpm', '每分钟识别词数（含停顿）', 1], ['omission_count', '疑似漏读（处）', 0],
  ]) {
    const row = body.insertRow();
    line(row, 'th', label).scope = 'row';
    for (const reading of [result.baseline, result.candidate]) {
      const value = reading[key];
      line(row, 'td', Number.isFinite(value) ? value.toFixed(precision) : '缺少记录');
    }
  }
  comparisonResult.append(table);
  if (result.baseline.audio_url) audio(comparisonResult, '基准首读录音', result.baseline.audio_url);
  if (result.candidate.audio_url) audio(comparisonResult, '对照首读录音', result.candidate.audio_url);

  if (!result.omissions?.length) {
    line(comparisonResult, 'p', result.omissions ? '两次记录均无疑似漏读提示。' : '有首读缺少疑似漏读记录。');
    return;
  }
  const labels = { both: '两次均提示', baseline_only: '仅基准提示', candidate_only: '仅对照提示' };
  line(comparisonResult, 'h3', '疑似漏读提示');
  const list = document.createElement('ul');
  let excerpt;
  for (const item of result.omissions) {
    const location = `${item.expected}（原文字符 ${item.start_offset + 1}）`;
    const detail = line(list, 'li', `${location} · ${labels[item.status]}`);
    for (const [url, label] of [[item.baseline_audio_url, '回听基准片段'], [item.candidate_audio_url, '回听对照片段']]) {
      if (url) {
        detail.append(' ');
        const button = line(detail, 'button', label);
        button.type = 'button';
        button.setAttribute('aria-label', `${label} ${location}`);
        button.addEventListener('click', async () => {
          excerpt ??= audio(comparisonResult, label);
          excerpt.setAttribute('aria-label', `${label} ${location}`);
          excerpt.src = url;
          try {
            await excerpt.play();
          } catch (error) {
            if (error.name !== 'AbortError') say('片段播放失败。');
          }
        });
      }
    }
  }
  comparisonResult.append(list);
}

function audio(parent, label, path) {
  const element = document.createElement('audio');
  element.controls = true;
  element.preload = 'none';
  if (path) element.src = path;
  element.setAttribute('aria-label', label);
  parent.append(element);
  return element;
}

function showWordPlayback(parent, report, source, label, offset = 0) {
  const recording = audio(parent, label, report.audio_url);
  const original = line(parent, 'p', source);
  original.dataset.wordPlayback = '';
  original.style.whiteSpace = 'pre-wrap';
  if (!report.word_timings?.length) {
    line(parent, 'p', '本次录音没有可同步的词时间。');
    return;
  }
  line(parent, 'p', '播放完整录音时按估计词时间高亮。点击词语可回听附近的原声。');
  const clip = audio(parent, '词语原声片段');
  clip.hidden = true;
  const characters = Array.from(source);
  const timed = [];
  let selected;
  let active;
  let frame;
  let cursor = 0;
  original.replaceChildren();
  for (const item of report.word_timings) {
    const start = item.start_offset - offset;
    const end = item.end_offset - offset;
    original.append(characters.slice(cursor, start).join(''));
    const button = line(original, 'button', characters.slice(start, end).join(''));
    button.type = 'button';
    button.setAttribute('aria-label', `回听 ${item.text}`);
    const entry = { item, button };
    timed.push(entry);
    button.addEventListener('click', async () => {
      recording.pause();
      selected = entry;
      clip.setAttribute('aria-label', `回听 ${item.text} 的原声片段`);
      clip.src = item.audio_url;
      clip.hidden = false;
      try {
        await clip.play();
      } catch (error) {
        if (error.name !== 'AbortError') say('词语原声片段播放失败，请重试。');
      }
    });
    cursor = end;
  }
  original.append(characters.slice(cursor).join(''));

  function highlight() {
    const time = recording.currentTime;
    const next = !clip.paused ? selected : recording.paused || recording.ended ? undefined
      : timed.find(({ item }) => item.start_seconds <= time && time < item.end_seconds);
    if (active === next) return;
    if (active) {
      active.button.textContent = active.item.text;
      active.button.removeAttribute('aria-current');
    }
    if (next) {
      next.button.replaceChildren();
      line(next.button, 'mark', next.item.text);
      next.button.setAttribute('aria-current', 'true');
    }
    active = next;
  }

  function sync() {
    cancelAnimationFrame(frame);
    if (!recording.isConnected) return;
    highlight();
    if (!recording.paused && !recording.ended) frame = requestAnimationFrame(sync);
  }

  for (const event of ['play', 'pause', 'seeked', 'ended']) recording.addEventListener(event, sync);
  for (const event of ['play', 'pause', 'ended', 'emptied']) clip.addEventListener(event, sync);
}

function showPauses(parent, report) {
  const analysis = report.pause_analysis;
  if (!analysis) return;
  if (analysis.status === 'unavailable') {
    line(parent, 'p', '本次停顿分析暂不可用。');
  } else if (analysis.status === 'no_reliable_speech') {
    line(parent, 'p', '检测到的语音不足，暂未生成停顿提示。');
  } else if (analysis.pauses.length === 0) {
    line(parent, 'p', `未检出达到 ${analysis.minimum_seconds} 秒的内部停顿。`);
  }
  const labels = { between_sentences: '句间停顿', within_sentence: '句内停顿', unclassified: '停顿' };
  for (const pause of analysis.pauses) {
    const label = labels[pause.kind];
    const duration = pause.duration_seconds.toFixed(3);
    const start = pause.start_seconds.toFixed(3);
    const end = pause.end_seconds.toFixed(3);
    line(parent, 'p', `${label} ${duration} 秒（${start}–${end} 秒）`);
    audio(parent, `回放${label} ${pause.id}`, pause.audio_url);
  }
}

function prepareRetry(segment) {
  if (pending || capture || draft || previousEditor || !segment) return;
  selectTarget(segment);
  rememberReading();
  say('已选重读句。可以先听示范，再读完整句段。');
  byId('record').focus();
}

function showRecognizer(parent, report) {
  const name = [report.asr?.engine, report.asr?.model].filter(Boolean).join(' / ');
  if (name) line(parent, 'p', `识别模型 ${name}`);
}

function recognizerChanged(firstModel, nextModel) {
  const fields = ['engine', 'version', 'ctranslate2', 'weights_sha256', 'cli_sha256', 'assets_sha256', 'runtime_sha256'];
  return fields.some(key => firstModel?.[key] != null && nextModel?.[key] != null
    && JSON.stringify(firstModel[key]) !== JSON.stringify(nextModel[key]));
}

function findingDescription(finding) {
  if (finding.kind === 'alignment_review') return '疑似漏读或词时间偏移，需核听 ' + finding.expected;
  if (finding.kind === 'suspected_substitution') return '疑似替换 ' + finding.expected + ' → ' + finding.spoken;
  if (finding.kind === 'suspected_repetition') return '疑似重复 ' + finding.spoken;
  if (finding.kind === 'suspected_addition') return '疑似增读 ' + finding.spoken;
  return '疑似漏读 ' + finding.expected;
}

function showReports() {
  const firstReport = byId('first-report');
  const retryReports = byId('retry-reports');
  for (const player of document.querySelectorAll('#first-report audio, #retry-reports audio')) player.pause();
  firstReport.replaceChildren();
  retryReports.replaceChildren();
  byId('reports').hidden = !first;
  if (!first) return;

  line(firstReport, 'h3', '首读');
  showRecognizer(firstReport, first);
  line(firstReport, 'p', `转写：${first.transcript}`);
  showWordPlayback(firstReport, first, article.body, '完整首读');
  if (first.findings.length === 0) line(firstReport, 'p', '未标出疑似朗读问题。可在上方直接选择要重读的句子。');
  for (const finding of first.findings) {
    const wording = finding.context?.text ? ` · 回放 ${finding.context.text}` : '';
    line(firstReport, 'p', findingDescription(finding) + wording);
    if (finding.audio_url) audio(firstReport, `${finding.expected ?? finding.spoken} 相邻录音`, finding.audio_url);
    const segment = article.retry_segments.find(item => item.start <= finding.start_offset && finding.end_offset <= item.end);
    if (segment) {
      const retry = line(firstReport, 'button', '重读所在句');
      retry.type = 'button';
      retry.setAttribute('aria-label', `重读完整句段 ${segment.text}`);
      retry.addEventListener('click', () => prepareRetry(segment));
    }
  }
  showPauses(firstReport, first);

  const statuses = { matched: '匹配', suspected_omission: '疑似漏读', unconfirmed: '未确认' };
  for (const [index, retry] of retries.entries()) {
    line(retryReports, 'h3', `重练 ${index + 1}`);
    showRecognizer(retryReports, retry);
    if (recognizerChanged(retry.first_asr ?? first.asr, retry.asr)) {
      line(retryReports, 'p', '这次重读的识别模型和首读不同。转写变化也可能来自模型。');
    }
    line(retryReports, 'p', `转写：${retry.transcript}`);
    for (const comparison of retry.comparison) {
      const status = {alignment_review: '需核听', suspected_substitution: '疑似替换'}[comparison.first_status] ?? '疑似漏读';
      line(retryReports, 'p', `${comparison.expected}：首读${status}，重练${statuses[comparison.retry_status]}`);
    }
    showWordPlayback(retryReports, retry, retry.sentence_text, `重练 ${index + 1} 录音`, retry.start_offset);
    for (const finding of retry.findings) {
      const context = finding.context?.text ? ` · 回放 ${finding.context.text}` : '';
      line(retryReports, 'p', '重读' + findingDescription(finding) + context);
      if (finding.audio_url) audio(retryReports, `重读 ${finding.expected ?? finding.spoken} 相邻录音`, finding.audio_url);
    }
    showPauses(retryReports, retry);
  }
  updateControls();
}

function clearDraft() {
  draft = undefined;
  preview.pause();
  preview.removeAttribute('src');
  preview.hidden = true;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
}

documentFile.addEventListener('change', updateControls);
form.noValidate = documentForm.noValidate = true;
documentForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (pending || capture || draft) return;
  if (!documentFile.files.length) return say('请先选择文件。');
  const fields = new FormData(documentForm);
  pending = true;
  updateControls();
  say('正在提取正文。');
  try {
    const preview = await api('/api/imports', { method: 'POST', body: fields });
    for (const player of document.querySelectorAll('audio')) player.pause();
    previousEditor ??= { title: form.elements.title.value, body: form.elements.body.value };
    byId('recording-panel').hidden = true;
    byId('reports').hidden = true;
    form.elements.title.value = preview.filename.replace(/\.(txt|docx|pdf)$/i, '');
    form.elements.body.value = preview.text;
    documentFile.value = '';
    const pages = preview.skipped_pages?.join('、');
    say(pages ? `已提取正文。第 ${pages} 页没有可提取的文字，请校对后保存文章。`
      : '已提取正文，请校对后保存文章。');
  } catch (error) {
    say(error.message);
    return;
  } finally {
    pending = false;
    updateControls();
  }
  form.elements.body.focus();
});

byId('discard-document').addEventListener('click', () => {
  if (pending || !previousEditor) return;
  form.elements.title.value = previousEditor.title;
  form.elements.body.value = previousEditor.body;
  previousEditor = undefined;
  documentFile.value = '';
  byId('recording-panel').hidden = !article;
  byId('reports').hidden = !first;
  updateControls();
  say('已取消导入。');
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (pending || capture || draft) return;
  const fields = Object.fromEntries(new FormData(form));
  if (!fields.title.trim() || !fields.body.trim()) return say('请输入文章标题和正文。');
  pending = true;
  updateControls();
  try {
    const version = await api('/api/articles', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(fields),
    });
    openArticle(version);
    say('文章已保存。可以播放首句示范或开始首读。');
  } catch (error) {
    say(error.message);
  } finally {
    pending = false;
    updateControls();
  }
});

existingArticle.addEventListener('change', () => {
  clearPracticeHistory();
  updateControls();
});
byId('open-practice-history').addEventListener('click', () => loadPracticeHistory());
byId('more-practice-history').addEventListener('click', () => loadPracticeHistory(true));
byId('practice-history').addEventListener('click', event => {
  if (event.target.closest('a[aria-disabled="true"]')) event.preventDefault();
});
comparisonForm.addEventListener('change', () => {
  clearPracticeComparison();
  updateControls();
});
comparisonForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (!practiceHistory || pending || capture || draft || previousEditor || byId('compare-practice').disabled) return;
  const query = new URLSearchParams({ baseline_id: baselineSelect.value, candidate_id: candidateSelect.value });
  pending = true;
  clearPracticeComparison();
  comparisonResult.hidden = false;
  line(comparisonResult, 'p', '正在读取首读对比。');
  updateControls();
  try {
    showPracticeComparison(await api(`/api/articles/${encodeURIComponent(practiceHistory.articleId)}/history/compare?${query}`));
  } catch (error) {
    comparisonResult.replaceChildren();
    line(comparisonResult, 'p', error.message);
  } finally {
    pending = false;
    updateControls();
  }
});
byId('open-article').addEventListener('click', async () => {
  if (pending || capture || draft || !existingArticle.value) return;
  const [articleId, versionId] = existingArticle.value.split(':');
  pending = true;
  updateControls();
  try {
    openArticle(await api(`/api/articles/${articleId}?version_id=${versionId}`));
  } catch (error) {
    say(error.message);
  } finally {
    pending = false;
    updateControls();
  }
});

demoSentence.addEventListener('change', changeDemo);
retrySentence.addEventListener('change', updateControls);
byId('choose-retry').addEventListener('click', () => {
  if (!retrySentence.value) return;
  prepareRetry(article.retry_segments.find(segment => String(segment.id) === retrySentence.value));
});
byId('return-first').addEventListener('click', () => {
  if (pending || capture || draft || !target?.firstAttemptId) return;
  selectTarget();
  rememberReading();
  say('已切换到整篇首读。');
});
byId('record').addEventListener('click', async () => {
  if (pending || capture || draft || previousEditor || !target) return;
  pending = true;
  for (const player of document.querySelectorAll('audio')) player.pause();
  say('正在等待麦克风授权。');
  updateControls();
  try {
    capture = await startRecording();
    pending = false;
    say('正在录音。');
    updateControls();
    draft = await capture.finished;
    previewUrl = URL.createObjectURL(draft);
    preview.src = previewUrl;
    preview.hidden = false;
    say('录音已停止。请先试听，再提交。');
  } catch (error) {
    say(error.name === 'NotAllowedError' ? '麦克风未获授权，请允许本机网页使用麦克风后重试。' : error.message);
  } finally {
    capture = undefined;
    pending = false;
    updateControls();
  }
});

byId('pause').addEventListener('click', () => {
  if (!capture) return;
  if (capture.state === 'recording') { capture.pause(); say('录音已暂停。'); }
  else if (capture.state === 'paused') { capture.resume(); say('正在录音。'); }
  updateControls();
});
byId('stop').addEventListener('click', () => {
  if (!capture) return;
  capture.stop();
  updateControls();
});
byId('discard').addEventListener('click', () => {
  clearDraft();
  say('已放弃本次录音。');
  updateControls();
});
byId('submit').addEventListener('click', async () => {
  if (pending || !draft) return;
  pending = true;
  updateControls();
  say('正在本机转写。');
  try {
    const isRetry = Boolean(target.firstAttemptId);
    const submitted = await uploadRecording(draft, target);
    clearDraft();
    clearPracticeHistory();
    if (isRetry) retries.push(submitted);
    else {
      first = submitted;
      retries = [];
      rememberReading();
    }
    showReports();
    say(isRetry ? '已保存重读录音和报告。' : '已保存整篇首读录音和报告。');
  } catch (error) {
    say(error.message);
  } finally {
    pending = false;
    updateControls();
  }
});

document.addEventListener('play', event => {
  const player = event.target;
  if (!(player instanceof HTMLAudioElement) || player.paused) return;
  if (capture || (pending && !draft)) {
    player.pause();
    return;
  }
  for (const other of document.querySelectorAll('audio')) {
    if (other !== player) other.pause();
  }
}, true);
window.addEventListener('pagehide', event => {
  capture?.close();
  if (!event.persisted && previewUrl) URL.revokeObjectURL(previewUrl);
});
window.addEventListener('pageshow', event => {
  if (event.persisted && practiceHistory && !byId('practice-history').hidden) loadPracticeHistory();
});

const url = new URL(location.href);
const savedId = url.searchParams.get('first_attempt_id');
const historyArticleId = url.searchParams.get('history_article_id');
pending = true;
updateControls();
try {
  for (const saved of await api('/api/articles')) putArticleInList(saved);
  if (savedId) {
    const firstUrl = `/api/attempts/${encodeURIComponent(savedId)}`;
    first = await api(firstUrl);
    retries = await api(`${firstUrl}/retries`);
    const version = await api(`/api/articles/${first.article_id}?version_id=${first.version_id}`);
    setArticle(version);
    putArticleInList(version);
    existingArticle.value = `${version.article_id}:${version.version_id}`;
    const savedSegmentId = url.searchParams.get('retry_segment_id');
    if (savedSegmentId !== null) {
      const savedSegment = version.retry_segments.find(item => String(item.id) === savedSegmentId);
      if (savedSegment) selectTarget(savedSegment);
      else {
        target = undefined;
        byId('target-title').textContent = '请选择重读句子';
        byId('target-text').textContent = '';
      }
    }
    showReports();
    say(target ? '已打开保存的朗读记录。' : '重读链接中的句子不可用，请在列表重新选择。');
  } else if (url.searchParams.has('article_id') && url.searchParams.has('version_id')) {
    const articleId = encodeURIComponent(url.searchParams.get('article_id'));
    const versionId = encodeURIComponent(url.searchParams.get('version_id'));
    openArticle(await api(`/api/articles/${articleId}?version_id=${versionId}`));
  }
} catch (error) {
  say(error.message);
} finally {
  pending = false;
  updateControls();
}
if (historyArticleId) {
  const option = [...existingArticle.options].find(item => item.value.startsWith(`${historyArticleId}:`));
  if (option) {
    if (!existingArticle.value.startsWith(`${historyArticleId}:`)) existingArticle.value = option.value;
    await loadPracticeHistory();
  }
}
