import { demoUrl, getArticle, getAttempt, getDemoTrack, getRetries, listArticles } from './api.mjs';
import { countReadingTokens, findRetrySegment, formatDate, readingParts, routeFor } from './model.mjs';
import { clockText, makeRecorder } from './recorder.mjs';
import { button, el, icon, iconButton, link, panel, select, statusBox } from './ui.mjs';

const DEMO_TIMING_WAIT_MS = 2000;

const pauseLabels = { between_sentences: '句间停顿', within_sentence: '句内停顿', unclassified: '停顿' };
const retryLabels = { matched: '重读时已匹配', suspected_omission: '重读仍提示疑似漏读', unconfirmed: '重读结果未确认' };

export async function showTraining(root, { route, openEditor, navigate, replaceRoute, track }) {
  const layout = el('div', 'shell training-shell');
  const rail = el('aside', 'rail');
  const main = el('div', 'workspace');
  const add = button('导入文章', 'plus', 'button primary');
  add.addEventListener('click', () => openEditor(null, 'training'));
  const navigation = el('nav', 'rail-list');
  navigation.setAttribute('aria-label', '我的文章');
  rail.append(add, el('h2', 'rail-heading', '我的文章'), navigation);
  const waiting = el('p', 'panel notice', '正在读取朗读练习…');
  waiting.setAttribute('role', 'status');
  main.append(waiting);
  layout.append(rail, main);
  root.replaceChildren(layout);

  const [articles, initial] = await Promise.all([listArticles(), route.attempt ? getAttempt(route.attempt) : null]);
  if (!root.isConnected) return;
  let first = initial;
  if (first?.scope === 'sentence') first = await getAttempt(first.first_attempt_id);
  const articleId = first?.article_id ?? route.article ?? articles[0]?.article_id;
  for (const article of articles.slice(0, 10)) {
    const item = link(article.title, routeFor('training', { article: article.article_id }), 'file', 'rail-link');
    if (String(article.article_id) === String(articleId)) item.setAttribute('aria-current', 'true');
    navigation.append(item);
  }
  navigation.append(link('打开文章库', '#library', 'arrow', 'rail-link library-link'));
  if (articles.length) {
    const chooser = select('选择练习文章', articles.map(item => [item.article_id, item.title]));
    chooser.classList.add('mobile-article-select');
    chooser.value = String(articleId);
    chooser.addEventListener('change', () => {
      navigate(routeFor('training', { article: chooser.value }));
      chooser.value = String(articleId);
    });
    rail.append(chooser);
  }
  if (!articleId) {
    const action = button('导入第一篇文章', 'plus', 'button primary');
    action.addEventListener('click', () => openEditor(null, 'training'));
    const box = panel('朗读训练', 'headphones');
    box.append(statusBox('从一篇文章开始', '导入英文文章，听示范、录下朗读并回听反馈。', 'book', action));
    main.replaceChildren(box);
    return;
  }
  const [article, savedRetries] = await Promise.all([
    getArticle(articleId, first?.version_id), first ? getRetries(first.attempt_id) : [],
  ]);
  if (!root.isConnected) return;

  let retries = savedRetries;
  let activeReport = initial ?? first;
  let retryTarget = first ? article.retry_segments.find(segment => segment.id === route.segment) : null;
  let selectedSegment = retryTarget ?? article.retry_segments[0];
  let mode = 'follow';
  let recorder;
  let activeWord;
  let currentWords = [];
  let textRanges = [];
  let highlightedSegment;
  const demoHighlights = typeof globalThis.Highlight === 'function' ? globalThis.CSS?.highlights : undefined;
  const demoHighlightKey = 'speakai-demo-word';
  let demoTrack;
  let demoRequest;
  let demoLoading = false;
  let demoFocused = false;
  let demoWordRanges = [];
  let demoWord;
  let demoFrame;
  let frame;
  let readingTokens = countReadingTokens(article.segments, retryTarget);

  const workspace = el('div', 'training-grid');
  const left = el('div', 'training-left');
  const aside = el('aside', 'feedback');
  const reader = el('section', 'panel reader');
  const readerHeading = el('div', 'reader-heading');
  const titleBlock = el('div');
  const title = el('h1', '', article.title);
  title.dir = 'auto';
  const paragraphs = article.segments.filter(part => part.kind === 'paragraph');
  titleBlock.append(title, el('p', 'muted', article.segments.filter(part => part.kind === 'word').length + ' 词 · '
    + paragraphs.length + ' 段 · 第 ' + article.version + ' 版'));
  const modes = el('div', 'mode-switch');
  modes.setAttribute('aria-label', '练习模式');
  const follow = button('跟读模式', 'headphones', 'mode');
  const independent = button('独立朗读', 'mic', 'mode');
  modes.append(follow, independent);
  readerHeading.append(titleBlock, modes);
  const targetBar = el('div', 'target-bar');
  const targetLabel = el('span', '', '整篇朗读');
  const leaveRetry = button('退出重读', null, 'button secondary slim');
  targetBar.append(targetLabel, leaveRetry);
  const body = el('div', 'reading-text');
  body.lang = 'en';

  const demoArea = el('div', 'demo-area');
  const demoAudio = el('audio');
  demoAudio.preload = 'none';
  const demoRow = el('div', 'demo-row');
  const demoButton = iconButton('播放示范', 'play', 'circle-button');
  const demoClock = el('span', 'audio-time', '00:00 / 00:00');
  const scrubber = el('input', 'scrubber');
  scrubber.type = 'range';
  scrubber.min = 0;
  scrubber.max = 1;
  scrubber.step = '.01';
  scrubber.value = 0;
  scrubber.setAttribute('aria-label', '示范播放进度');
  const speed = select('示范播放速度', [['0.75', '0.75×'], ['1', '1.0×'], ['1.25', '1.25×'], ['1.5', '1.5×']]);
  speed.value = '1';
  const demoPicker = el('div', 'demo-picker');
  const sentenceSelect = select('示范句段', article.retry_segments.map((segment, index) => [segment.id, (index + 1) + '. ' + segment.text]));
  demoPicker.append(el('span', '', '示范读音'), sentenceSelect);
  demoRow.append(demoButton, demoClock, scrubber, speed);
  const demoMessage = el('p', 'inline-message');
  demoMessage.setAttribute('role', 'status');
  demoArea.append(demoPicker, demoRow, demoMessage, demoAudio);
  reader.append(readerHeading, targetBar, body, demoArea);

  const overview = panel('评测结果', 'target');
  const reports = el('div', 'report-content');
  overview.append(reports);
  const evidence = panel('待改进内容', 'volume');
  const findings = el('div', 'findings');
  const clip = el('audio', 'audio clip-player');
  clip.controls = true;
  clip.preload = 'none';
  clip.hidden = true;
  clip.setAttribute('aria-label', '原声片段');
  const clipStatus = el('p', 'inline-message');
  clipStatus.setAttribute('role', 'status');
  evidence.append(findings, clipStatus, clip);
  aside.append(overview, evidence);
  left.append(reader);
  workspace.append(left, aside);
  main.replaceChildren(workspace);
  const characters = Array.from(article.body);
  const actions = [];
  let reportPlayer;

  function stopPlayback(except) {
    for (const audio of workspace.querySelectorAll('audio')) {
      if (audio !== except) audio.pause();
    }
    if (except !== demoAudio) clearDemoFocus();
  }

  function routeReport() {
    replaceRoute(routeFor('training', {
      article: article.article_id, attempt: first?.attempt_id, segment: retryTarget?.id,
    }));
  }

  function paintText() {
    const words = [...(activeReport?.word_timings ?? [])].sort((a, b) => a.start_offset - b.start_offset);
    const segments = article.retry_segments;
    let segmentIndex = 0;
    let wordIndex = 0;
    currentWords = [];
    textRanges = [];
    highlightedSegment = undefined;
    activeWord = null;
    const rows = paragraphs.map(paragraph => {
      const line = el('p');
      const firstSegment = segmentIndex;
      while (segmentIndex < segments.length && segments[segmentIndex].end <= paragraph.end) segmentIndex += 1;
      const firstWord = wordIndex;
      while (wordIndex < words.length && words[wordIndex].start_offset < paragraph.end) wordIndex += 1;
      const parts = readingParts(characters, paragraph, words.slice(firstWord, wordIndex), segments.slice(firstSegment, segmentIndex));
      for (const part of parts) {
        const node = part.item ? button(null, null, 'inline-word') : el('span', 'sentence');
        node.textContent = part.text;
        if (part.item) {
          node.setAttribute('aria-label', '回听 ' + part.text);
          node.addEventListener('click', () => playClip(part.item.audio_url, '回听 ' + part.text + ' 的原声片段', node));
          currentWords.push({ node, item: part.item });
        }
        textRanges.push({ node, start: part.start, end: part.end });
        line.append(node);
      }
      return line;
    });
    body.replaceChildren(...rows);
    mapDemoWords();
    syncDemo();
    syncDemoWord();
    updateActions();
  }

  function highlightWord(node) {
    if (activeWord === node) return;
    activeWord?.removeAttribute('aria-current');
    activeWord = node;
    activeWord?.setAttribute('aria-current', 'true');
  }

  async function playClip(url, label, word) {
    if (!url || recorder?.capturing()) return;
    stopPlayback(clip);
    clip.setAttribute('aria-label', label);
    clip.hidden = false;
    clipStatus.textContent = label;
    clip.src = url;
    try {
      await clip.play();
      highlightWord(word);
    } catch (error) {
      if (error.name !== 'AbortError') clipStatus.textContent = '无法播放这段原声，请重试。';
    }
  }

  function syncDemo() {
    const playing = !demoAudio.paused && !demoAudio.ended;
    demoButton.replaceChildren(icon(playing ? 'pause' : 'play'));
    const label = playing ? '暂停示范' : '播放示范';
    demoButton.setAttribute('aria-label', label);
    demoButton.title = label;
    const hasDuration = Number.isFinite(demoAudio.duration);
    demoClock.textContent = clockText(demoAudio.currentTime) + ' / ' + clockText(demoAudio.duration);
    scrubber.max = hasDuration ? demoAudio.duration : 1;
    scrubber.value = hasDuration ? demoAudio.currentTime : 0;
    scrubber.disabled = !hasDuration || recorder?.capturing();
    const activeSegment = (playing || retryTarget) ? selectedSegment : null;
    if (highlightedSegment !== activeSegment) {
      for (const { node, start, end } of textRanges) {
        node.classList.toggle('sentence-active', Boolean(activeSegment && start < activeSegment.end && end > activeSegment.start));
      }
      highlightedSegment = activeSegment;
    }
  }

  function mapDemoWords() {
    demoWordRanges = [];
    if (!demoHighlights || !demoTrack?.words.length) return;
    let row = 0;
    for (const word of demoTrack.words) {
      const start = demoTrack.segment.start + word.start_offset;
      const end = demoTrack.segment.start + word.end_offset;
      while (textRanges[row]?.end <= start) row += 1;
      let tail = row;
      while (textRanges[tail]?.end < end) tail += 1;
      const first = textRanges[row];
      const last = textRanges[tail];
      if (!first || !last || first.start > start || start >= end || end > last.end) continue;
      const range = document.createRange();
      range.setStart(first.node.firstChild, characters.slice(first.start, start).join('').length);
      range.setEnd(last.node.firstChild, characters.slice(last.start, end).join('').length);
      demoWordRanges.push({ word, range });
    }
  }

  function syncDemoWord() {
    cancelAnimationFrame(demoFrame);
    if (!demoHighlights) return;
    const time = demoAudio.currentTime;
    const active = demoFocused && !demoAudio.ended &&
      demoWordRanges.find(({ word }) => word.start_seconds <= time && time < word.end_seconds);
    if (active !== demoWord) {
      if (active) {
        demoHighlights.set(demoHighlightKey, new Highlight(active.range));
        const visible = body.getBoundingClientRect();
        const wordBounds = active.range.getBoundingClientRect();
        if (wordBounds.top < visible.top) body.scrollTop += wordBounds.top - visible.top - 12;
        else if (wordBounds.bottom > visible.bottom) body.scrollTop += wordBounds.bottom - visible.bottom + 12;
      } else demoHighlights.delete(demoHighlightKey);
      demoWord = active;
    }
    if (demoFocused && !demoAudio.paused && !demoAudio.ended) demoFrame = requestAnimationFrame(syncDemoWord);
  }

  function clearDemoFocus() {
    demoRequest?.abort();
    demoRequest = null;
    demoLoading = false;
    if (demoTrack?.waiting) demoTrack = null;
    demoFocused = false;
    demoMessage.textContent = '';
    syncDemoWord();
    updateActions();
  }

  function showDemoHint(track) {
    if (demoTrack !== track || !demoFocused) return;
    demoMessage.textContent = track.words.length ? '' : track.waiting
      ? '正在准备逐词高亮。' : '本句段使用整句高亮。';
  }

  async function prepareDemo(segment) {
    const pending = new AbortController();
    const { signal } = pending;
    demoRequest = pending;
    demoLoading = true;
    updateActions();
    try {
      const readTrack = timings => getDemoTrack(article, segment, { signal, timings }).catch(() => null);
      const timings = demoHighlights ? readTrack(true) : null;
      const source = timings ? await readTrack(false) : null;
      if (signal.aborted || !root.isConnected) return;
      const track = { segment, words: [], waiting: Boolean(timings && source) };
      demoTrack = track;
      demoWordRanges = [];
      demoAudio.src = source?.audio_url ?? demoUrl(article, segment);
      if (track.waiting) {
        const aligned = timings.then(result => {
          if (signal.aborted || demoTrack !== track) return;
          track.waiting = false;
          if (result?.audio_url === source.audio_url && Array.isArray(result.words)) track.words = result.words;
          mapDemoWords();
          syncDemoWord();
          showDemoHint(track);
        });
        let timer;
        try { await Promise.race([aligned, new Promise(resolve => { timer = setTimeout(resolve, DEMO_TIMING_WAIT_MS); })]); }
        finally { clearTimeout(timer); }
      }
      return signal.aborted ? undefined : track;
    } finally {
      if (demoRequest === pending) {
        demoLoading = false;
        updateActions();
      }
    }
  }

  async function toggleDemo() {
    if (!selectedSegment || demoLoading || recorder?.capturing()) return;
    if (!demoAudio.paused) { demoAudio.pause(); return; }
    stopPlayback(demoAudio);
    demoMessage.textContent = '正在准备示范…';
    const track = demoTrack?.segment === selectedSegment ? demoTrack : await prepareDemo(selectedSegment);
    if (!track) return;
    demoFocused = true;
    demoAudio.playbackRate = Number(speed.value);
    try {
      await demoAudio.play();
      showDemoHint(track);
    } catch (error) {
      if (demoTrack !== track || !demoFocused) return;
      clearDemoFocus();
      if (error.name === 'NotAllowedError') demoMessage.textContent = '示范已准备好，请再次点击播放。';
      else if (error.name !== 'AbortError') {
        demoTrack = null;
        demoMessage.textContent = '示范暂时无法播放，请重试。';
      }
    }
  }

  function changeDemo(segment) {
    selectedSegment = segment;
    clearDemoFocus();
    demoTrack = null;
    demoWordRanges = [];
    demoAudio.pause();
    demoAudio.removeAttribute('src');
    demoAudio.load();
    if (segment) sentenceSelect.value = String(segment.id);
    syncDemo();
  }

  function setMode(next) {
    mode = next;
    follow.setAttribute('aria-pressed', String(mode === 'follow'));
    independent.setAttribute('aria-pressed', String(mode === 'independent'));
    demoArea.hidden = mode === 'independent';
    if (mode === 'independent') {
      demoAudio.pause();
      clearDemoFocus();
    }
  }

  follow.addEventListener('click', () => setMode('follow'));
  independent.addEventListener('click', () => setMode('independent'));
  demoButton.addEventListener('click', toggleDemo);
  speed.addEventListener('change', () => { demoAudio.playbackRate = Number(speed.value); });
  scrubber.addEventListener('input', () => { demoAudio.currentTime = Number(scrubber.value); });
  sentenceSelect.addEventListener('change', () => {
    changeDemo(article.retry_segments.find(item => item.id === Number(sentenceSelect.value)));
  });
  for (const event of ['loadedmetadata', 'timeupdate', 'play', 'pause', 'ended', 'emptied', 'seeking', 'seeked', 'ratechange']) {
    demoAudio.addEventListener(event, () => {
      syncDemo();
      syncDemoWord();
    });
  }
  clip.addEventListener('ended', () => highlightWord(null));
  clip.addEventListener('pause', () => highlightWord(null));

  function syncReportPlayer(player) {
    cancelAnimationFrame(frame);
    if (!player.isConnected) return;
    if (player.paused || player.ended) {
      if (clip.paused) highlightWord(null);
      return;
    }
    const time = player.currentTime;
    const match = currentWords.find(({ item }) => item.start_seconds <= time && time < item.end_seconds);
    highlightWord(match?.node);
    frame = requestAnimationFrame(() => syncReportPlayer(player));
  }

  function updateActions() {
    const busy = recorder?.busy();
    const locked = busy || recorder?.dirty();
    add.disabled = Boolean(locked);
    for (const action of actions) action.disabled = Boolean(locked);
    leaveRetry.disabled = Boolean(locked);
    leaveRetry.hidden = !retryTarget;
    targetBar.hidden = !retryTarget;
    targetLabel.textContent = retryTarget ? '句段重读 · ' + retryTarget.text : '整篇朗读';
    sentenceSelect.disabled = Boolean(retryTarget) || Boolean(recorder?.capturing()) || !selectedSegment;
    demoButton.disabled = Boolean(demoLoading || recorder?.capturing()) || !selectedSegment;
    follow.disabled = independent.disabled = Boolean(recorder?.capturing());
  }

  function setTarget(segment, focus = true) {
    retryTarget = segment;
    readingTokens = countReadingTokens(article.segments, retryTarget);
    changeDemo(segment ?? selectedSegment);
    if (segment) setMode('follow');
    routeReport();
    recorder.refresh();
    if (focus && segment) recorder.focus();
  }
  leaveRetry.addEventListener('click', () => setTarget(null));

  function evidenceRow(label, description, audioUrl, onRetry) {
    const row = el('div', 'finding');
    const top = el('div', 'finding-top');
    top.append(el('strong', '', label));
    if (audioUrl) {
      const play = iconButton('回听 ' + label, 'volume');
      play.addEventListener('click', () => playClip(audioUrl, '回听 ' + label));
      top.append(play);
    }
    row.append(top);
    if (description) row.append(el('p', '', description));
    if (onRetry) {
      const jump = button('重读所在句', 'reset', 'button secondary slim');
      jump.addEventListener('click', onRetry);
      actions.push(jump);
      row.append(jump);
    }
    return row;
  }

  function renderReport() {
    reportPlayer?.pause();
    clip.pause();
    clip.hidden = true;
    clip.removeAttribute('src');
    clipStatus.textContent = '';
    reports.replaceChildren();
    findings.replaceChildren();
    actions.length = 0;
    if (!activeReport) {
      reports.append(statusBox('完成一次朗读后查看结果', '提交录音即可回听原声、查看疑似漏读和停顿。', 'mic'));
      findings.append(el('p', 'muted', '可先听示范读音，再开始录音。'));
      paintText();
      return;
    }

    const isRetry = activeReport.scope === 'sentence';
    const versions = [[first.attempt_id, '首读 · ' + formatDate(first.created_at)], ...retries.map((retry, index) => [
      retry.attempt_id, '重读 ' + (index + 1) + ' · ' + formatDate(retry.created_at),
    ])];
    const reportSelect = select('查看朗读报告', versions);
    reportSelect.value = activeReport.attempt_id;
    reportSelect.addEventListener('change', () => {
      activeReport = [first, ...retries].find(report => report.attempt_id === reportSelect.value);
      renderReport();
      reports.querySelector('select')?.focus();
    });

    const metrics = el('div', 'report-metrics');
    for (const [label, value] of [
      ['录音时长', Number.isFinite(activeReport.duration_seconds) ? activeReport.duration_seconds.toFixed(1) + ' 秒' : '—'],
      ['识别词数', activeReport.recognized_words?.length ?? '—'],
      ['疑似漏读', activeReport.findings?.length ?? '—'],
    ]) {
      const metric = el('div');
      metric.append(el('strong', '', value), el('span', '', label));
      metrics.append(metric);
    }

    reportPlayer = el('audio', 'audio');
    reportPlayer.controls = true;
    reportPlayer.preload = 'none';
    reportPlayer.src = activeReport.audio_url;
    reportPlayer.setAttribute('aria-label', isRetry ? '回放完整重读' : '回放完整首读');
    const player = reportPlayer;
    const playbackMessage = el('p', 'inline-message');
    playbackMessage.setAttribute('role', 'status');
    player.addEventListener('error', () => { playbackMessage.textContent = '这段录音暂时无法播放，请检查录音是否仍保存在本机。'; });
    player.addEventListener('play', () => {
      if (recorder?.capturing()) { player.pause(); return; }
      stopPlayback(player);
      syncReportPlayer(player);
    });
    for (const event of ['pause', 'seeked', 'ended']) player.addEventListener(event, () => syncReportPlayer(player));
    const transcript = el('details', 'transcript');
    transcript.append(el('summary', '', '查看识别文本'));
    const transcription = el('p', '', activeReport.transcript || '这段录音没有可显示的识别文本。');
    transcription.lang = 'en';
    transcript.append(transcription);
    reports.append(reportSelect, metrics, player, playbackMessage, transcript);

    const retryChoice = select('要重读的句段', [['', '选择要重读的句段'], ...article.retry_segments.map(segment => [segment.id, segment.text])]);
    const retryJump = button('整句重读', 'reset', 'button primary');
    retryChoice.value = retryTarget?.id ?? '';
    function jump() {
      if (retryChoice.value === '') { retryChoice.focus(); return; }
      setTarget(article.retry_segments.find(segment => segment.id === Number(retryChoice.value)));
    }
    retryJump.addEventListener('click', jump);
    actions.push(reportSelect, retryChoice, retryJump);
    const actionBox = el('div', 'retry-actions');
    actionBox.append(retryChoice, retryJump);
    reports.append(actionBox);

    if (!activeReport.findings?.length) findings.append(el('p', 'muted', '本次转写没有标出疑似漏读。'));
    else findings.append(el('p', 'muted', '疑似漏读来自转写对齐，可回听原声核对。'));

    for (const finding of activeReport.findings ?? []) {
      const segment = findRetrySegment(article.retry_segments, finding);
      findings.append(evidenceRow('疑似漏读 · ' + finding.expected,
        finding.context?.text ? '邻近原声：' + finding.context.text : '没有可定位的相邻原声。',
        finding.audio_url, segment ? () => { retryChoice.value = segment.id; setTarget(segment); } : null));
    }

    const analysis = activeReport.pause_analysis;
    for (const pause of analysis?.pauses ?? []) {
      findings.append(evidenceRow(pauseLabels[pause.kind] ?? '停顿',
        pause.start_seconds.toFixed(2) + '–' + pause.end_seconds.toFixed(2) + ' 秒 · 持续 ' + pause.duration_seconds.toFixed(2) + ' 秒',
        pause.audio_url));
    }
    if (analysis?.status === 'unavailable') findings.append(el('p', 'muted', '本次停顿分析暂不可用。'));
    if (analysis?.status === 'no_reliable_speech') findings.append(el('p', 'muted', '可用于停顿分析的语音不足。'));
    if (analysis?.status === 'measured' && !analysis.pauses.length) findings.append(el('p', 'muted', '未检出符合报告条件的内部停顿。'));
    for (const comparison of activeReport.comparison ?? []) {
      findings.append(el('p', 'muted', comparison.expected + ' · ' + (retryLabels[comparison.retry_status] ?? '待复核')));
    }
    paintText();
  }

  recorder = makeRecorder({
    target: () => retryTarget
      ? { firstAttemptId: first.attempt_id, retrySegmentId: retryTarget.id }
      : { articleId: article.article_id, versionId: article.version_id },
    blockMessage: () => readingTokens === 0 ? '这个范围没有可评测的词或数字。' : readingTokens > 500
      ? '这个范围超过 500 个词或数字。请先在文章库将所需部分另存为短文。' : '',
    onChange: updateActions, stopPlayback,
    onSaved(report) {
      if (report.scope === 'article') { first = report; retries = []; }
      else retries.push(report);
      activeReport = report;
      routeReport();
      renderReport();
      reports.querySelector('select')?.focus();
    },
  });
  left.append(recorder.panel);
  track({
    dirty: recorder.dirty, busy: recorder.busy,
    close() { stopPlayback(); cancelAnimationFrame(frame); recorder.close(); },
  });
  setMode('follow');
  changeDemo(selectedSegment);
  renderReport();
}
