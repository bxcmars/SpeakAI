import { lastDemo } from './activity.mjs';
import { matches, reviewNote } from './integrity.mjs';
import { previewTranscript, reviewIntegrity, demoUrl, getArticle, getAttempt, getDemoTrack, getRetries, listArticles, wordDemoUrl } from './api.mjs';
import { reviewControl } from './coach.mjs';
import { listeningRanges, retrySummary } from './practice.mjs';
import { acousticPanel } from './acoustic.mjs';
import { countReadingTokens, findRetrySegment, formatDate, readingParts, routeFor } from './model.mjs';
import { clockText, makeRecorder } from './recorder.mjs';
import { button, el, icon, iconButton, link, panel, select, statusBox } from './ui.mjs';


const pauseLabels = { between_sentences: '句间停顿', within_sentence: '句内停顿', unclassified: '停顿' };
const retryLabels = { matched: '重读转写已匹配', suspected_omission: '重读仍提示疑似漏读', unconfirmed: '重读结果未确认' };
const findingLabels = {
  alignment_review: '疑似漏读或词时间偏移，需核听',
  suspected_omission: '疑似漏读', suspected_substitution: '疑似替换',
  suspected_repetition: '疑似重复', suspected_addition: '疑似增读',
};
const retryChoiceValue = target => (target.kind === 'sentence' ? 'sentence:' : 'segment:') + target.id;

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
  for (const article of articles) {
    const item = link(article.title, routeFor('training', { article: article.article_id }), 'file', 'rail-link');
    if (String(article.article_id) === String(articleId)) item.setAttribute('aria-current', 'true');
    navigation.append(item);
  }
  navigation.append(link('打开文章库', '#library', 'arrow', 'rail-link library-link'));
  const current = navigation.querySelector('[aria-current]');
  if (current && navigation.scrollHeight > navigation.clientHeight) {
    const offset = current.getBoundingClientRect().bottom - navigation.getBoundingClientRect().bottom;
    if (offset > 0) navigation.scrollTop = Math.ceil(offset);
  }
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

  const sentences = article.segments.filter(part => part.kind === 'sentence');
  const retryTargets = new Map([...sentences, ...article.retry_segments].map(target => [retryChoiceValue(target), target]));
  const canRetry = part => first?.scope !== 'selection' ||
    (part.start < first.end_offset && first.start_offset < part.end);
  let retries = savedRetries;
  let activeReport = initial ?? first;
  let retryTarget = first ? retryTargets.get('sentence:' + route.sentence) ?? retryTargets.get('segment:' + route.segment) : null;
  if (retryTarget && !canRetry(retryTarget)) retryTarget = null;
  let selectedSegment = retryTarget && retryTarget.kind !== 'sentence' ? retryTarget : article.retry_segments[0];
  let mode = 'follow';
  let recorder;
  let activeWord;
  let currentWords = [];
  let textRanges = [];
  let highlightedSegment;
  const touchReader = matchMedia('(pointer: coarse)');
  const demoHighlights = !touchReader.matches && typeof globalThis.Highlight === 'function'
    ? globalThis.CSS?.highlights : undefined;
  const demoHighlightKey = 'speakai-demo-word';
  let demoTrack;
  let demoRequest;
  const upcoming = new Map();
  let demoLoading = false;
  let demoHintTimer;
  let demoFocused = false;
  let demoPlaying = false;
  let demoQueue = [];
  let demoIndex = 0;
  let demoWordRanges = [];
  let demoWord;
  let demoFrame;
  let frame;
  let readingTokens = countReadingTokens(article.segments, retryTarget);

  const workspace = el('div', 'training-grid');
  const left = el('div', 'training-left');
  const aside = el('aside', 'feedback');
  aside.tabIndex = 0;
  aside.setAttribute('aria-label', '评测结果与发音反馈');
  const reader = el('section', 'panel reader');
  const readerHeading = el('div', 'reader-heading');
  const titleBlock = el('div');
  const title = el('h1', '', article.title);
  title.dir = 'auto';
  const paragraphs = article.segments.filter(part => part.kind === 'paragraph');
  const demoWords = article.segments.filter(part => part.kind === 'word');
  titleBlock.append(title, el('p', 'muted', demoWords.length + ' 词 · '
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

  function preference(key, choices, fallback) {
    try {
      const value = localStorage.getItem('speakai.reader.' + key);
      if (choices.includes(value)) return value;
    } catch { /* Private browsing can disable storage. */ }
    return fallback;
  }
  function remember(key, value) {
    try { localStorage.setItem('speakai.reader.' + key, value); } catch { /* Keep session controls usable. */ }
  }
  const tools = el('div', 'reader-tools');
  const smaller = button('A−', null, 'font-down');
  const larger = button('A+', null, 'font-up');
  smaller.setAttribute('aria-label', '缩小正文字号');
  larger.setAttribute('aria-label', '放大正文字号');
  const focusToggle = button('专注模式', null, 'focus-toggle');
  tools.append(smaller, larger, focusToggle);
  let size = Number(preference('size', ['-2', '0', '2', '4', '6', '8'], '0'));
  function resizeText(delta) {
    size = Math.min(8, Math.max(-2, size + delta));
    body.style.setProperty('--reader-offset', size + 'px');
    smaller.disabled = size === -2;
    larger.disabled = size === 8;
    if (delta) remember('size', size);
  }
  resizeText(0);
  smaller.onclick = () => resizeText(-2);
  larger.onclick = () => resizeText(2);
  function setFocusMode(enabled) {
    layout.classList.toggle('reading-focus', enabled);
    focusToggle.setAttribute('aria-pressed', String(enabled));
    focusToggle.textContent = enabled ? '退出专注' : '专注模式';
  }
  setFocusMode(false);
  focusToggle.onclick = () => setFocusMode(!layout.classList.contains('reading-focus'));
  layout.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !event.defaultPrevented && layout.classList.contains('reading-focus')) setFocusMode(false);
  });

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
  const scopeOptions = ['word', 'sentence', 'paragraph', 'article'];
  let preferredScope = preference('scope', scopeOptions, 'sentence');
  let scope = preferredScope;
  const scopes = el('div', 'demo-scopes');
  scopes.setAttribute('role', 'group');
  scopes.setAttribute('aria-label', '示范范围');
  for (const [key, label] of [['word', '单词'], ['sentence', '句段'], ['paragraph', '段落'], ['article', '全文']]) {
    const choice = button(label, null, 'demo-scope');
    choice.value = key;
    choice.onclick = () => {
      preferredScope = key;
      remember('scope', key);
      if (scope === key) return;
      scope = key;
      changeDemo();
    };
    scopes.append(choice);
  }
  const voiceSelect = select('示范口音', [['american', '美式英语'], ['british', '英式英语']]);
  for (const [key, control] of [['voice', voiceSelect], ['speed', speed]]) {
    control.value = preference(key, Array.from(control.options, option => option.value), control.value);
    control.addEventListener('change', () => remember(key, control.value));
  }
  const caption = el('span', 'demo-caption', '示范读音');
  caption.prepend(icon('headphones'));
  demoPicker.append(caption, scopes, voiceSelect);
  const demoTargets = el('div', 'demo-picker demo-targets');
  const previous = iconButton('上一项', 'chevron', 'icon-button demo-prev');
  const next = iconButton('下一项', 'chevron', 'icon-button demo-next');
  const segmentChoices = segments => segments.map((segment, index) => [
    segment.id, (index + 1) + '. ' + segment.text,
  ]);
  const sentenceSelect = select('示范句段', segmentChoices(article.retry_segments));
  const paragraphSelect = select('示范段落', paragraphs.map((part, i) => [part.id, '第 ' + (i + 1) + ' 段']));
  const wordSelect = select('示范单词', segmentChoices(demoWords));
  const queueSelect = select('示范播放句段', []);
  const firstPanel = el('div', 'first-range');
  const firstMode = select('首读评测范围', [['follow', '跟随示范'], ['word', '单词'],
    ['segment', '句段'], ['paragraph', '段落'], ['article', '全文']]);
  const firstItem = select('首读评测内容', []);
  const firstPreview = el('span', 'muted');
  firstPreview.setAttribute('aria-live', 'polite');
  firstPanel.append(el('strong', '', '首读评测范围'), firstMode, firstItem, firstPreview);
  const items = { word: demoWords, segment: article.retry_segments, paragraph: paragraphs };
  const demoControls = { word: wordSelect, segment: sentenceSelect, paragraph: paragraphSelect };
  const kindNames = { word: '单词', segment: '句段', paragraph: '段落', article: '全文' };
  let firstRange = {};
  function syncFirstRange() {
    firstPanel.hidden = Boolean(retryTarget);
    firstMode.disabled = firstItem.disabled = Boolean(recorder?.busy() || recorder?.dirty());
    if (retryTarget || firstMode.disabled) return;
    const followDemo = firstMode.value === 'follow';
    const kind = followDemo ? (scope === 'sentence' ? 'segment' : scope) : firstMode.value;
    const control = followDemo ? demoControls[kind] : firstItem;
    const part = items[kind]?.[control.selectedIndex];
    firstItem.hidden = followDemo || kind === 'article';
    firstRange = part ? { firstKind: kind, firstId: part.id } : {};
    readingTokens = kind !== 'article' && !part ? 0 : countReadingTokens(article.segments, part);
    firstPreview.textContent = part ? kindNames[kind] + ' ' + (control.selectedIndex + 1) + ' · ' + part.text
      : kind === 'article' ? '全文 · ' + readingTokens + ' 词' : '没有可用内容';
    firstPreview.title = firstPreview.textContent;
  }
  firstMode.onchange = () => {
    const kind = firstMode.value;
    firstItem.replaceChildren();
    if (items[kind]) {
      for (const [id, text] of segmentChoices(items[kind])) firstItem.add(new Option(text, id));
      firstItem.selectedIndex = demoControls[kind].selectedIndex;
    }
    recorder.refresh();
  };
  firstItem.onchange = () => recorder.refresh();
  demoTargets.append(previous, paragraphSelect, sentenceSelect, wordSelect, queueSelect, next);
  function stepTarget(offset) {
    const control = currentTarget();
    if (!control || control.disabled) return;
    const index = control.selectedIndex + offset;
    if (index < 0 || index >= control.options.length) return;
    const resume = demoPlaying;
    control.selectedIndex = index;
    control.dispatchEvent(new Event('change'));
    if (resume && control !== queueSelect) startDemo();
  }
  function currentTarget() {
    return [queueSelect, sentenceSelect, wordSelect, paragraphSelect].find(control => !control.hidden);
  }
  function syncSteps() {
    const control = currentTarget();
    previous.disabled = !control || control.disabled || control.selectedIndex <= 0;
    next.disabled = !control || control.disabled || control.selectedIndex >= control.options.length - 1;
    const unit = control === wordSelect ? '个单词' : control === paragraphSelect ? '段' : '句';
    for (const [step, direction] of [[previous, '上一'], [next, '下一']]) {
      step.title = direction + unit;
      step.setAttribute('aria-label', step.title);
    }
  }
  previous.onclick = () => stepTarget(-1);
  next.onclick = () => stepTarget(1);
  demoRow.append(demoButton, demoClock, scrubber, speed);
  const demoMessage = el('p', 'inline-message');
  demoMessage.setAttribute('role', 'status');
  demoArea.append(demoPicker, demoTargets, demoRow, demoMessage, demoAudio);
  const tip = el('div', 'reading-tip');
  const review = el('section', 'word-review');
  review.hidden = true;
  review.setAttribute('aria-label', '原文核听');
  const reviewText = el('strong');
  reviewText.setAttribute('aria-live', 'polite');
  const reviewButtons = el('div', 'review-buttons');
  const closeReview = iconButton('关闭核听', 'close');
  review.append(reviewText, closeReview, reviewButtons);
  const toolbar = el('div', 'reading-toolbar');
  toolbar.append(tip, tools);
  reader.append(readerHeading, targetBar, body, toolbar, review, demoArea);

  const overview = panel('评测结果', 'target');
  const reports = el('div', 'report-content');
  overview.append(reports);
  const evidence = el('details', 'panel integrity-panel');
  const integrityTitle = el('summary', '', '朗读完整性检查');
  evidence.append(integrityTitle);
  const practice = panel('专项训练', 'target');
  const exercises = el('div', 'report-content');
  practice.append(exercises);
  const findings = el('div', 'findings');
  const clip = el('audio', 'audio clip-player');
  clip.controls = true;
  clip.preload = 'none';
  clip.hidden = true;
  clip.setAttribute('aria-label', '原声片段');
  const clipStatus = el('p', 'inline-message');
  clipStatus.setAttribute('role', 'status');
  evidence.append(findings, clipStatus, clip);
  aside.append(overview);
  left.append(reader);
  workspace.append(left, aside);
  main.replaceChildren(workspace);
  const characters = Array.from(article.body);
  const actions = [];
  let reportPlayer;
  let acoustic;
  let retryChoice;
  let clipQueue = [];
  let clipTarget;
  let replayFocus;

  function stopPlayback(except) {
    if (except !== clip) {
      clipQueue = [];
      focusReplay(null);
    }
    for (const audio of workspace.querySelectorAll('audio')) {
      if (audio !== except) audio.pause();
    }
    if (except !== demoAudio) clearDemoFocus();
  }

  function routeReport() {
    const completeSentence = retryTarget?.kind === 'sentence';
    replaceRoute(routeFor('training', {
      article: article.article_id, attempt: activeReport?.attempt_id,
      sentence: completeSentence ? retryTarget.id : null,
      segment: completeSentence ? null : retryTarget?.id,
    }));
  }

  let selectedReview;
  let markers = [];
  let wordButtons = [];
  let tabWord;

  function tabStop(node) {
    if (tabWord) tabWord.tabIndex = -1;
    tabWord = node;
    if (node) node.tabIndex = 0;
  }

  body.addEventListener('focusin', event => {
    if (event.target.matches('.inline-word')) tabStop(event.target);
  });
  body.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const index = wordButtons.indexOf(event.target);
    if (index < 0) return;
    const targets = { ArrowLeft: index - 1, ArrowRight: index + 1, Home: 0, End: wordButtons.length - 1 };
    if (!Object.hasOwn(targets, event.key)) return;
    event.preventDefault();
    wordButtons[targets[event.key]]?.focus();
  });

  function reveal(node) {
    const area = body.getBoundingClientRect();
    const rect = node.getBoundingClientRect();
    if (rect.top < area.top || rect.bottom > area.bottom) {
      body.scrollTop += rect.top - area.top - (area.height - rect.height) / 2;
    }
  }

  function dismissReview() {
    selectedReview?.removeAttribute('aria-pressed');
    selectedReview = null;
    review.hidden = true;
    if (review.contains(clip)) {
      clip.pause();
      clip.hidden = true;
      evidence.append(clipStatus, clip);
      clipStatus.textContent = '';
    }
  }
  closeReview.addEventListener('click', () => {
    const previous = selectedReview;
    dismissReview();
    previous?.focus();
  });

  function listenAt(node, item) {
    if (recorder.capturing()) return;
    selectedReview?.removeAttribute('aria-pressed');
    selectedReview = node;
    tabStop(node);
    node.setAttribute('aria-pressed', 'true');
    reveal(node);
    const finding = item.finding;
    const word = demoWords.find(w => w.start === item.start_offset && w.end === item.end_offset);
    const sentence = sentences.find(s => s.start <= item.start_offset && item.end_offset <= s.end);
    const index = markers.indexOf(node);
    const label = finding?.user_disputed ? '已标记误识别' : finding ? findingLabels[finding.kind] : '原声';
    reviewText.textContent = (index < 0 ? '' : (index + 1) + ' / ' + markers.length + ' · ')
      + node.textContent + ' · ' + label;
    review.hidden = false;
    reviewButtons.replaceChildren();
    const replay = button(finding ? '听上下文' : '听原声', 'volume', 'button secondary slim');
    const play = () => playClip((finding ?? item).audio_url, replay.textContent + ' · ' + node.textContent, node, review);
    replay.addEventListener('click', play);
    reviewButtons.append(replay);
    demoAction(reviewButtons, word, '听单词示范', review);
    if (sentence && !article.deleted) {
      const retry = button('重读整句', 'reset', 'button primary slim practice-retry');
      retry.disabled = recorder.busy() || recorder.dirty();
      retry.addEventListener('click', () => setTarget(sentence));
      reviewButtons.append(retry);
    }
    if (index >= 0 && markers.length > 1) {
      const next = button('下一处', 'arrow', 'button secondary slim next-review');
      next.addEventListener('click', () => {
        markers[(index + 1) % markers.length].click();
        reviewButtons.querySelector('.next-review')?.focus({ preventScroll: true });
      });
      reviewButtons.append(next);
    }
    play();
    review.scrollIntoView({ block: 'nearest' });
  }

  function paintText() {
    focusReplay(null);
    dismissReview();
    markers = [];
    wordButtons = [];
    const words = activeReport ? listeningRanges(activeReport, characters)
      : mode === 'follow' && !article.deleted
        ? demoWords.map(word => ({ start_offset: word.start, end_offset: word.end, demo: word })) : [];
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
          wordButtons.push(node);
          node.tabIndex = -1;
          node.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight Home End');
          const { demo, finding } = part.item;
          if (demo) {
            node.setAttribute('aria-label', '听单词示范 ' + part.text);
            node.addEventListener('click', () => {
              if (recorder.capturing()) return;
              scope = 'word';
              wordSelect.value = String(demo.id);
              changeDemo();
              startDemo();
            });
          } else {
            if (finding && !finding.user_disputed) {
              markers.push(node);
              node.classList.add('needs-review');
            } else if (!finding) currentWords.push({ node, item: part.item });
            node.setAttribute('aria-label', finding ? (finding.user_disputed ? '已标记误识别' : findingLabels[finding.kind]) + '，核听上下文 ' + part.text : '回听 ' + part.text);
            node.addEventListener('click', () => listenAt(node, part.item));
          }
        }
        textRanges.push({ node, start: part.start, end: part.end });
        line.append(node);
      }
      return line;
    });
    body.replaceChildren(...rows);
    tabStop(wordButtons[0]);
    tip.hidden = !words.length;
    tip.textContent = activeReport ? '点词回听原声' : '点击正文单词，听所选口音的示范';
    if (markers.length) {
      tip.textContent += '，虚线词可听上下文';
      const start = button('核听 ' + markers.length + ' 处', 'headphones', 'button secondary slim');
      start.addEventListener('click', () => markers[0].click());
      tip.append(start);
    }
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
    if (!replayFocus) syncSentence(node && textRanges.find(range => range.node === node));
    if (node) reveal(node);
  }

  function focusReplay(target) {
    if (replayFocus === target && !target) return;
    if (replayFocus) paintDemoWord(null);
    replayFocus = target;
    if (!target) {
      syncSentence(null);
      return;
    }
    const row = textRanges.findIndex(part => part.start <= target.start && target.start < part.end);
    if (row < 0) return;
    const active = wordRange(row, target.start, target.end);
    if (!active) return;
    syncSentence(target);
    const painted = paintDemoWord(active);
    reveal(painted);
    const rect = painted.getBoundingClientRect();
    if (rect.bottom < 0 || rect.top > window.innerHeight) body.scrollIntoView({ block: 'center' });
  }

  async function playClip(url, label, word, host = evidence, remaining = [], rate = 1, target = null) {
    if (!url || recorder?.capturing()) return;
    if (host !== review) dismissReview();
    stopPlayback(clip);
    clipTarget = target;
    focusReplay(target);
    clipQueue = remaining;
    if (clip.parentElement !== host) host.append(clipStatus, clip);
    clip.setAttribute('aria-label', label);
    clip.hidden = false;
    clipStatus.textContent = label;
    clip.defaultPlaybackRate = rate;
    clip.src = url;
    clip.playbackRate = rate;
    try {
      await clip.play();
      highlightWord(word);
    } catch (error) {
      if (error.name !== 'AbortError') {
        clipQueue = [];
        clipStatus.textContent = '无法播放这段音频，请重试。';
      }
    }
  }

  function syncDemo() {
    const playing = !demoAudio.paused && !demoAudio.ended;
    const label = demoPlaying ? '暂停示范' : '播放示范';
    if (demoButton.getAttribute('aria-label') !== label) {
      demoButton.replaceChildren(icon(demoPlaying ? 'pause' : 'play'));
      demoButton.setAttribute('aria-label', label);
      demoButton.title = label;
    }
    const hasDuration = Number.isFinite(demoAudio.duration);
    demoClock.textContent = clockText(demoAudio.currentTime) + ' / ' + clockText(demoAudio.duration);
    scrubber.max = hasDuration ? demoAudio.duration : 1;
    scrubber.value = hasDuration ? demoAudio.currentTime : 0;
    scrubber.disabled = !hasDuration || recorder?.capturing();
    const item = demoQueue[demoIndex];
    if (!activeWord && !replayFocus) syncSentence(playing ? item : null);
  }

  function syncSentence(part) {
    const activeSegment = part && (sentences.find(sentence =>
      sentence.start <= part.start && part.start < sentence.end) ?? part);
    if (highlightedSegment !== activeSegment) {
      for (const { node, start, end } of textRanges) {
        node.classList.toggle('sentence-active', Boolean(activeSegment && start < activeSegment.end && end > activeSegment.start));
      }
      highlightedSegment = activeSegment;
    }
  }

  function wordRange(row, start, end) {
    let tail = row;
    while (textRanges[tail]?.end < end) tail += 1;
    const first = textRanges[row];
    const last = textRanges[tail];
    if (!first || !last || first.start > start || start >= end || end > last.end) return;
    const range = document.createRange();
    range.setStart(first.node.firstChild, characters.slice(first.start, start).join('').length);
    range.setEnd(last.node.firstChild, characters.slice(last.start, end).join('').length);
    return { range, start, end, row, tail };
  }

  function mapDemoWords() {
    demoWordRanges = [];
    if (!demoTrack?.words.length) return;
    let row = 0;
    for (const word of demoTrack.words) {
      const start = demoTrack.segment.start + word.start_offset;
      const end = demoTrack.segment.start + word.end_offset;
      while (textRanges[row]?.end <= start) row += 1;
      const active = wordRange(row, start, end);
      if (!active) continue;
      const previous = demoWordRanges.at(-1);
      // Bridge tiny gaps in the visual cue only, never across missing words.
      if (previous && word.start_seconds - previous.until <= 0.12 &&
          previous.until < word.start_seconds &&
          !/[a-z]/i.test(demoTrack.segment.text.slice(previous.word.end_offset, word.start_offset))) {
        previous.until = word.start_seconds;
      }
      demoWordRanges.push({ word, until: word.end_seconds, ...active });
    }
  }

  // Keep the word visible even when the browser cannot paint CSS custom highlights.
  let clearWordPaint;
  function paintDemoWord(active) {
    clearWordPaint?.();
    clearWordPaint = null;
    demoHighlights?.delete(demoHighlightKey);
    if (!active) return;
    const { row, tail, start, end, range } = active;
    if (demoHighlights) demoHighlights.set(demoHighlightKey, new Highlight(range));
    const first = textRanges[row];
    if (row === tail && first.start === start && first.end === end) {
      first.node.classList.add('demo-current');
      clearWordPaint = () => first.node.classList.remove('demo-current');
      return first.node;
    }
    if (demoHighlights) return range;
    // A report can contain a whole unmatched phrase in one span. Mark only its timed slice.
    const marks = [];
    for (const part of textRanges.slice(row, tail + 1)) {
      const from = Math.max(start, part.start);
      const to = Math.min(end, part.end);
      const mark = el('span', 'demo-current', characters.slice(from, to).join(''));
      part.node.replaceChildren(characters.slice(part.start, from).join(''), mark, characters.slice(to, part.end).join(''));
      marks.push(mark);
    }
    clearWordPaint = () => {
      for (const mark of marks) {
        const parent = mark.parentNode;
        if (parent) parent.textContent = parent.textContent;
      }
    };
    return marks[0];
  }

  function syncDemoWord() {
    cancelAnimationFrame(demoFrame);
    const time = demoAudio.currentTime;
    const active = demoFocused && !demoAudio.ended &&
      demoWordRanges.find(({ word, until }) => word.start_seconds <= time && time < until);
    if (active !== demoWord) {
      const painted = paintDemoWord(active);
      if (painted) {
        const visible = body.getBoundingClientRect();
        const wordBounds = painted.getBoundingClientRect();
        if (wordBounds.top < visible.top) body.scrollTop += wordBounds.top - visible.top - 12;
        else if (wordBounds.bottom > visible.bottom) body.scrollTop += wordBounds.bottom - visible.bottom + 12;
      }
      demoWord = active;
    }
    if (demoFocused && !demoAudio.paused && !demoAudio.ended) demoFrame = requestAnimationFrame(syncDemoWord);
  }

  function prefetchDemo(count = 2) {
    const voice = voiceSelect.value;
    for (const segment of demoQueue.slice(demoIndex + 1, demoIndex + 1 + count)) {
      if (upcoming.has(segment)) continue;
      const pending = new AbortController();
      const { signal } = pending;
      const source = getDemoTrack(article, segment, { signal, timings: false, voice }).catch(() => null);
      const timings = source.then(result => result && !signal.aborted
        ? getDemoTrack(article, segment, { signal, voice }).catch(() => null) : null);
      upcoming.set(segment, { pending, source, timings });
    }
  }

  function clearDemoFocus(keepQueue = false) {
    demoRequest?.abort();
    demoRequest = null;
    if (!keepQueue) {
      for (const item of upcoming.values()) item.pending.abort();
      upcoming.clear();
    }
    demoLoading = false;
    demoFocused = false;
    demoPlaying = false;
    setDemoHint('');
    syncDemo();
    syncDemoWord();
    updateActions();
  }

  function setDemoHint(text, delayed = false) {
    clearTimeout(demoHintTimer);
    demoMessage.textContent = delayed ? '' : text;
    if (delayed) {
      demoHintTimer = setTimeout(() => {
        if (demoPlaying && root.isConnected) demoMessage.textContent = text;
      }, 300);
    }
  }

  async function prepareDemo(segment, preloaded) {
    const pending = new AbortController();
    const { signal } = pending;
    if (preloaded) signal.addEventListener('abort', () => preloaded.pending.abort(), { once: true });
    const voice = voiceSelect.value;
    demoRequest = pending;
    demoLoading = true;
    updateActions();
    try {
      const isWord = segment.kind === 'word';
      prefetchDemo(1);
      const aligned = isWord ? null : await (preloaded?.timings ??
        getDemoTrack(article, segment, { signal, voice }).catch(() => null));
      const source = preloaded ? await preloaded.source : aligned;
      if (signal.aborted || !root.isConnected) return;
      const words = isWord ? [{ start_offset: 0, end_offset: segment.end - segment.start,
        start_seconds: 0, end_seconds: Infinity }] : aligned?.words;
      function unavailable() {
        resetDemoTrack();
        setDemoHint('逐词高亮准备失败，已停止播放。请点击播放重试。');
      }
      if (!isWord && (!aligned?.audio_url || aligned.audio_url !== source?.audio_url ||
          !Array.isArray(words) || !words.length || words.some(word =>
            !Number.isFinite(word?.start_seconds) || !Number.isFinite(word.end_seconds) ||
            word.start_seconds < 0 || word.end_seconds <= word.start_seconds ||
            !Number.isInteger(word.start_offset) || !Number.isInteger(word.end_offset) ||
            word.start_offset < 0 || word.end_offset > segment.end - segment.start))) return unavailable();
      demoTrack = { segment, words };
      mapDemoWords();
      if (demoWordRanges.length !== words.length) return unavailable();
      let url = isWord ? wordDemoUrl(article, segment, voice) : aligned.audio_url;
      const nextSegment = demoQueue[demoIndex + 1];
      if (!isWord && nextSegment && paragraphs.some(p => p.start <= segment.start && nextSegment.end <= p.end)) {
        url += '&continuous=true';
      }
      demoAudio.src = url;
      return demoTrack;
    } finally {
      if (demoRequest === pending) {
        demoLoading = false;
        updateActions();
      }
    }
  }

  async function startDemo(preloaded = null) {
    const segment = demoQueue[demoIndex];
    if (!segment || recorder?.capturing()) return;
    stopPlayback(demoAudio);
    demoPlaying = true;
    syncDemo();
    setDemoHint('正在准备逐词高亮…', true);
    const track = demoTrack?.segment === segment ? demoTrack : await prepareDemo(segment, preloaded);
    if (!track || !demoPlaying) return;
    if (!preloaded && (touchReader.matches || innerWidth <= 710)) {
      const top = document.querySelector('.top')?.getBoundingClientRect().bottom ?? 0;
      const rect = body.getBoundingClientRect();
      if (rect.top < top || rect.bottom > innerHeight) window.scrollBy(0, rect.top - top - 6);
    }
    demoFocused = true;
    demoAudio.playbackRate = Number(speed.value);
    try {
      await demoAudio.play();
      if (demoTrack !== track || !demoPlaying) return;
      setDemoHint('');
      if (!retryTarget) {
        const unit = scope === 'word' ? '词' : scope === 'sentence' ? '句段' : '句';
        const position = scope === 'word' ? wordSelect.selectedIndex : scope === 'sentence'
          ? sentenceSelect.selectedIndex : sentences.indexOf(segment);
        remember('position', JSON.stringify({ article: article.article_id, version: article.version_id,
          scope, paragraph: paragraphSelect.value, id: segment.id, label: '第 ' + (position + 1) + ' ' + unit }));
      }
      prefetchDemo();
    } catch (error) {
      if (demoTrack !== track || !demoPlaying) return;
      clearDemoFocus();
      if (error.name === 'NotAllowedError') demoMessage.textContent = '示范已准备好，请再次点击播放。';
      else if (error.name !== 'AbortError') {
        demoTrack = null;
        demoMessage.textContent = '示范暂时无法播放，请重试。';
      }
    }
  }

  function toggleDemo() {
    if (demoPlaying) {
      if (demoLoading) clearDemoFocus();
      demoPlaying = false;
      setDemoHint('');
      demoAudio.pause();
      syncDemo();
      return;
    }
    if (demoAudio.ended && demoIndex > 0) moveDemo(0);
    startDemo();
  }

  function resetDemoTrack(keepQueue = false) {
    clearDemoFocus(keepQueue);
    demoTrack = null;
    demoWordRanges = [];
    demoAudio.pause();
    demoAudio.removeAttribute('src');
    demoAudio.load();
  }

  function moveDemo(index, automatic = false) {
    if (index < 0 || index >= demoQueue.length || index === demoIndex) return;
    const resume = demoPlaying;
    const preloaded = upcoming.get(demoQueue[index]);
    if (resume) upcoming.delete(demoQueue[index]);
    resetDemoTrack(automatic);
    demoIndex = index;
    queueSelect.value = String(demoQueue[index].id);
    syncSteps();
    if (resume) startDemo(preloaded);
  }

  function changeDemo(segment = selectedSegment) {
    if (segment?.kind !== 'sentence') selectedSegment = segment;
    const demoSegment = retryTarget ?? selectedSegment;
    const completeSentence = retryTarget?.kind === 'sentence';
    resetDemoTrack();
    if (retryTarget) scope = 'sentence';
    for (const choice of scopes.children) {
      choice.setAttribute('aria-pressed', String(choice.value === scope));
      if (choice.value === 'sentence') choice.firstChild.textContent = completeSentence ? '完整句' : '句段';
    }
    const paragraph = paragraphs.find(item => item.id === Number(paragraphSelect.value));
    const word = demoWords.find(item => item.id === Number(wordSelect.value));
    if (scope === 'article') demoQueue = sentences;
    else if (scope === 'paragraph') demoQueue = sentences.filter(item => paragraph &&
      paragraph.start <= item.start && item.end <= paragraph.end);
    else if (scope === 'word') demoQueue = word ? [word] : [];
    else demoQueue = demoSegment ? [demoSegment] : [];
    demoIndex = 0;
    if (demoSegment && !completeSentence) sentenceSelect.value = String(demoSegment.id);
    sentenceSelect.hidden = scope !== 'sentence' || completeSentence;
    paragraphSelect.hidden = scope !== 'paragraph';
    wordSelect.hidden = scope !== 'word';
    queueSelect.hidden = demoQueue.length <= 1;
    queueSelect.replaceChildren();
    if (!queueSelect.hidden) {
      for (const [id, text] of segmentChoices(demoQueue)) {
        const option = el('option', '', text);
        option.value = id;
        queueSelect.append(option);
      }
    }
    demoTargets.hidden = !currentTarget();
    syncDemo();
    recorder?.refresh();
  }

  function setMode(next) {
    const changed = mode !== next;
    mode = next;
    if (changed && !activeReport) paintText();
    follow.setAttribute('aria-pressed', String(mode === 'follow'));
    independent.setAttribute('aria-pressed', String(mode === 'independent'));
    demoArea.hidden = mode === 'independent';
    if (mode === 'independent') {
      dismissReview();
      demoAudio.pause();
      clearDemoFocus();
    }
  }

  follow.addEventListener('click', () => setMode('follow'));
  independent.addEventListener('click', () => setMode('independent'));
  demoButton.addEventListener('click', toggleDemo);
  speed.addEventListener('change', () => { demoAudio.playbackRate = Number(speed.value); });
  scrubber.addEventListener('input', () => { demoAudio.currentTime = Number(scrubber.value); });
  for (const control of [voiceSelect, paragraphSelect, wordSelect]) {
    control.addEventListener('change', () => changeDemo());
  }
  sentenceSelect.addEventListener('change', () => {
    changeDemo(article.retry_segments.find(item => item.id === Number(sentenceSelect.value)));
  });
  queueSelect.addEventListener('change', () => moveDemo(demoQueue.findIndex(item => item.id === Number(queueSelect.value))));
  for (const event of ['loadedmetadata', 'timeupdate', 'play', 'pause', 'ended', 'emptied', 'seeking', 'seeked', 'ratechange']) {
    demoAudio.addEventListener(event, () => {
      syncDemo();
      syncDemoWord();
    });
  }
  demoAudio.addEventListener('ended', () => {
    if (!demoPlaying) return;
    if (demoIndex + 1 < demoQueue.length) moveDemo(demoIndex + 1, true);
    else {
      demoPlaying = false;
      setDemoHint('');
      syncDemo();
    }
  });
  clip.addEventListener('play', () => {
    if (recorder.capturing()) clip.pause();
    else {
      stopPlayback(clip);
      if (clipTarget !== replayFocus) focusReplay(clipTarget);
    }
  });
  clip.addEventListener('ended', () => {
    highlightWord(null);
    const next = clipQueue.shift();
    if (next && clip.isConnected) playClip(next.url, next.label, undefined, clip.parentElement, clipQueue, next.rate ?? 1, next.target);
  });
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
    for (const action of workspace.querySelectorAll('.practice-retry')) action.disabled = Boolean(locked);
    leaveRetry.disabled = Boolean(locked);
    leaveRetry.hidden = !retryTarget;
    targetBar.hidden = !retryTarget;
    targetLabel.textContent = retryTarget
      ? (retryTarget.kind === 'sentence' ? '完整句重读 · ' : '句段重读 · ') + retryTarget.text
      : '整篇朗读';
    const capturing = Boolean(recorder?.capturing());
    if (capturing) dismissReview();
    tip.hidden = capturing || !wordButtons.length;
    if (wordButtons.length && wordButtons[0].disabled !== capturing) {
      for (const word of wordButtons) word.disabled = capturing;
    }
    sentenceSelect.disabled = capturing || Boolean(retryTarget);
    for (const choice of scopes.children) choice.disabled = sentenceSelect.disabled;
    voiceSelect.disabled = paragraphSelect.disabled = wordSelect.disabled = queueSelect.disabled = speed.disabled = capturing;
    demoButton.disabled = capturing || !demoQueue.length;
    syncSteps();
    follow.disabled = independent.disabled = Boolean(recorder?.capturing());
  }

  function setTarget(segment, focus = true) {
    if (segment && !canRetry(segment)) return;
    dismissReview();
    retryTarget = segment;
    if (!segment) scope = preferredScope;
    if (retryChoice) retryChoice.value = segment ? retryChoiceValue(segment) : '';
    readingTokens = countReadingTokens(article.segments, retryTarget);
    changeDemo(segment ?? selectedSegment);
    if (segment) setMode('follow');
    routeReport();
    recorder.refresh();
    if (focus && segment) recorder.focus();
  }
  leaveRetry.addEventListener('click', () => setTarget(null));

  function evidenceRow(label, description, audioUrl, onRetry, host = evidence) {
    const row = el('div', 'finding');
    const top = el('div', 'finding-top');
    top.append(el('strong', '', label));
    if (audioUrl) {
      const play = iconButton('回听 ' + label, 'volume');
      play.addEventListener('click', () => playClip(audioUrl, '回听 ' + label, undefined, host));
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

  function demoAction(row, part, label, host = evidence) {
    if (!part || article.deleted) return;
    const listen = button(label, 'volume', 'button secondary slim');
    listen.addEventListener('click', () => {
      const url = part.kind === 'word' ? wordDemoUrl : demoUrl;
      playClip(url(article, part, voiceSelect.value), label + ' · ' + part.text, undefined, host);
    });
    row.append(listen);
  }

  function coach(item, {word, cue}) {
    const [a, b] = cue.seconds;
    const original = '/api/attempts/' + encodeURIComponent(activeReport.attempt_id) + '/audio#t=' + a + ',' + b;
    const actions = el('div', 'correction-actions');
    const demo = button('标准示范', 'volume', 'button secondary slim');
    const hear = button('回听原声', 'play', 'button secondary slim');
    const compare = button('示范与原声对比', 'play', 'button secondary slim');
    const retry = button('重新跟读', 'reset', 'button primary slim practice-retry');
    const sentence = sentences.find(s => s.start <= word.start && word.end <= s.end);
    const label = '原声 · ' + word.text;
    const play = (url, title, queue = []) => playClip(url, title, undefined, acoustic.section, queue, 1, word);
    demo.onclick = () => play(wordDemoUrl(article, word, voiceSelect.value), '标准示范 · ' + word.text);
    hear.onclick = () => play(original, label);
    compare.onclick = () => play(wordDemoUrl(article, word, voiceSelect.value), '标准示范 · ' + word.text,
      [{url:original, label, target:word}]);
    retry.disabled = Boolean(recorder.busy() || recorder.dirty());
    retry.onclick = () => {
      if (recorder.busy() || recorder.dirty()) return;
      stopPlayback();
      setTarget(sentence);
      focusReplay(word);
    };
    if (!article.deleted) actions.append(demo, compare);
    actions.append(hear);
    if (!article.deleted && sentence && canRetry(sentence)) actions.append(retry);
    item.append(actions);
  }

  let reviewRequest;
  function renderReport() {
    reviewRequest?.abort();
    evidence.ontoggle = null;
    evidence.append(clipStatus, clip);
    acoustic?.close();
    acoustic?.section.remove();
    acoustic = null;
    reportPlayer?.pause();
    clipQueue = [];
    clip.pause();
    clip.hidden = true;
    clipTarget = null;
    clip.removeAttribute('src');
    clipStatus.textContent = '';
    reports.replaceChildren();
    findings.replaceChildren();
    exercises.replaceChildren();
    practice.remove();
    evidence.remove();
    evidence.open = false;
    actions.length = 0;
    if (!activeReport) {
      reports.append(statusBox('完成一次朗读后查看结果', '提交后可回听原声、查看发音表现，选一句重读练习。', 'mic'));
      paintText();
      return;
    }

    const isRetry = activeReport.scope === 'sentence';
    const versions = [[first.attempt_id, (kindNames[first.first_kind] ?? '全文') + '首读 · ' + formatDate(first.created_at)], ...retries.map((retry, index) => [
      retry.attempt_id, '重读 ' + (index + 1) + ' · ' + formatDate(retry.created_at),
    ])];
    const reportSelect = select('查看朗读报告', versions);
    reportSelect.value = activeReport.attempt_id;
    reportSelect.addEventListener('change', () => {
      activeReport = [first, ...retries].find(report => report.attempt_id === reportSelect.value);
      routeReport();
      renderReport();
      reports.querySelector('select')?.focus();
    });

    const metrics = el('div', 'report-metrics');
    for (const [label, value] of [
      ['录音时长', Number.isFinite(activeReport.duration_seconds) ? activeReport.duration_seconds.toFixed(1) + ' 秒' : '—'],
      ['识别词数', activeReport.recognized_words?.length ?? '—'],
      ['原始提示', activeReport.findings?.length ?? '—'],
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
    const legacy = ['faster-whisper', 'whisper.cpp'].includes(activeReport.asr?.engine);
    const preview = el('div', 'transcript-preview');
    const transcript = el('details', 'transcript');
    transcript.append(el('summary', '', legacy ? '查看原始识别文本（Whisper）' : '查看识别文本'));
    const transcription = el('p', '', activeReport.transcript || '这段录音没有可显示的识别文本。');
    transcription.lang = 'en';
    transcript.append(transcription);
    reports.append(reportSelect, player, playbackMessage);
    findings.append(metrics);
    if (legacy) findings.append(preview);
    findings.append(transcript);

    retryChoice = select('重读范围', [['', '选择完整句或句段']]);
    for (const [label, targets] of [['完整句', sentences], ['按标点分段', article.retry_segments]]) {
      const available = targets.filter(canRetry);
      if (!available.length) continue;
      const group = el('optgroup');
      group.label = label;
      for (const target of available) {
        const option = el('option', '', target.text);
        option.value = retryChoiceValue(target);
        group.append(option);
      }
      retryChoice.append(group);
    }
    const retryJump = button('开始重读', 'reset', 'button primary');
    retryChoice.value = retryTarget ? retryChoiceValue(retryTarget) : '';
    function jump() {
      if (retryChoice.value === '') { retryChoice.focus(); return; }
      setTarget(retryTargets.get(retryChoice.value));
    }
    retryJump.addEventListener('click', jump);
    actions.push(reportSelect, retryChoice, retryJump);
    const actionBox = el('div', 'retry-actions');
    actionBox.append(retryChoice, retryJump);
    if (!article.deleted) {
      exercises.append(el('p', 'muted', '选一句重读，提交后与首读对照。'), actionBox,
        link('进入专项训练', routeFor('records', { view: 'practice', attempt: first.attempt_id }), 'target', 'button secondary slim'));
    }

    const checkStatus = el('p', 'muted');
    checkStatus.setAttribute('role', 'status');
    const checks = new Map();
    findings.append(checkStatus);
    if (!activeReport.findings?.length) findings.append(el('p', 'muted', '本次转写没有标出疑似朗读问题。'));
    else findings.append(el('p', 'muted', '漏读、替换、增读、重复均为转写提示，请回听核对，不计入发音分。'));

    const report = activeReport;
    const reviewCount = el('p', 'review-note');
    function updateReviewCount() {
      const count = report.findings.filter(item => item.user_disputed).length;
      reviewCount.textContent = '已标记误识别 ' + count + ' 处 · 标记只调整练习建议，不修改原始转写或评分。';
    }
    if (report.findings?.length) {
      updateReviewCount();
      findings.append(reviewCount);
    }
    for (const finding of report.findings ?? []) {
      const label = findingLabels[finding.kind];
      if (!label) continue;
      let segment = findRetrySegment(article.retry_segments, finding);
      if (!segment && finding.kind === 'suspected_addition') {
        const distance = part => Math.min(Math.abs(finding.start_offset - part.start), Math.abs(finding.start_offset - part.end));
        segment = [...article.retry_segments].sort((left, right) => distance(left) - distance(right))[0];
      }
      const wording = finding.kind === 'suspected_substitution'
        ? finding.expected + ' → ' + finding.spoken : finding.spoken ?? finding.expected;
      const context = finding.context;
      const time = Number.isFinite(context?.start_seconds) && Number.isFinite(context?.end_seconds)
        ? context.start_seconds.toFixed(2) + '–' + context.end_seconds.toFixed(2) + ' 秒' : '';
      const description = context?.text ? [context.text, time].filter(Boolean).join(' · ')
        : time || (finding.audio_url ? '回听对应原声。' : '没有可定位的原声片段。');
      const detail = finding.kind === 'alignment_review'
        ? '转写含该词，但词时间内缺少对应音素。请核对相邻原声。' + description : description;
      const row = evidenceRow((legacy ? '原始提示 · ' : '') + label + ' · ' + wording, detail, finding.audio_url,
        segment && !article.deleted ? () => setTarget(segment) : null);
      demoAction(row, segment, '听句段示范');
      if (segment && finding.audio_url && !article.deleted) {
        const slow = button('慢速示范 → 原声', 'play', 'button secondary slim slow-compare');
        slow.onclick = () => playClip(demoUrl(article, segment, voiceSelect.value), '1 / 2 · 0.75 倍句段示范',
          undefined, row, [{ url: finding.audio_url, label: '2 / 2 · 原声上下文' }], 0.75);
        row.append(slow);
      }
      const check = el('p', 'muted');
      checks.set(finding, check);
      row.append(check);
      check.hidden = Boolean(finding.user_disputed);
      reviewControl(row, report, finding, () => {
        check.hidden = Boolean(finding.user_disputed);
        updateReviewCount();
        if (activeReport === report && root.isConnected) paintText();
      });
      findings.append(row);
    }

    async function refreshTranscript(signal) {
      preview.replaceChildren(el('p', 'muted', '正在用当前模型重新识别原录音…'));
      try {
        const data = await previewTranscript(report.attempt_id, signal);
        if (signal.aborted) return;
        const name = data.engine === 'parakeet' ? 'Parakeet' : data.engine;
        const text = el('p', '', data.text);
        text.lang = 'en';
        preview.replaceChildren(el('strong', '', name + ' 复核文本'), text);
        for (const [finding, note] of checks) {
          if (!['suspected_omission', 'suspected_substitution'].includes(finding.kind)) continue;
          const match = data.matches.find(w => w.start_offset === finding.start_offset && w.end_offset === finding.end_offset);
          if (!match) continue;
          const heading = note.parentElement.querySelector('.finding-top strong');
          heading.textContent = name + ' 复核 · ' + match.text + ' 与原文一致';
          heading.parentElement.after(el('p', 'muted', '原始提示 · ' + findingLabels[finding.kind] + ' · ' +
            [finding.expected, finding.spoken].filter(Boolean).join(' → ')));
        }
      } catch {
        if (!signal.aborted) preview.replaceChildren(el('p', 'muted', '重新识别未完成，仍可查看原始文本。'));
      }
    }

    let pending = false;
    let previewStarted = false;
    evidence.ontoggle = async () => {
      if (!evidence.open || pending) return;
      pending = true;
      reviewRequest = new AbortController();
      const {signal} = reviewRequest;
      if (legacy && !previewStarted) {
        previewStarted = true;
        refreshTranscript(signal);
      }
      checkStatus.textContent = '正在用 R003 复核转写，可先回听原声…';
      try {
        const result = await reviewIntegrity(report.attempt_id, signal);
        if (signal.aborted) return;
        if (result.status !== 'reviewed') {
          checkStatus.textContent = result.status === 'busy'
            ? '本机正在评测，请稍后重新展开复核。'
            : 'R003 暂无可用证据，本轮仅显示转写提示。';
          return;
        }
        evidence.ontoggle = null;
        const {events, anchors} = result;
        const used = new Set();
        for (const [finding, note] of checks) {
          const event = events.find(e => matches(finding, e));
          if (event) used.add(event);
          note.textContent = reviewNote(finding, event, anchors);
        }
        checkStatus.textContent = 'ASR 与 R003 已复核 · ' + anchors.length + ' 个词有声学定位，' +
          events.length + ' 处 R003 内容提示。';
        for (const event of events) {
          if (used.has(event)) continue;
          const [a,b] = event.seconds;
          const title = 'R003 · ' + findingLabels['suspected_' + event.kind] + ' · ' +
            [event.expected, event.heard].filter(Boolean).join(' → ');
          const extra = event.phone === 'phones_sparse' || event.phone === 'conflicting_phones'
            ? reviewNote(null, event, anchors) : '仅为 R003 转写对齐提示，请回听核对。';
          findings.append(evidenceRow(title, a.toFixed(2) + '–' + b.toFixed(2) + ' 秒 · ' + extra,
            report.audio_url + '#t=' + a + ',' + b));
        }
      } catch {
        if (!signal.aborted) checkStatus.textContent = '声学复核未完成，保留原转写提示。重新展开可重试。';
      } finally {
        pending = false;
      }
    };

    const analysis = activeReport.pause_analysis;
    if (analysis?.pauses?.length) {
      const details = el('details', 'transcript pause-details');
      details.append(el('summary', '', '停顿记录 · ' + analysis.pauses.length + ' 处'),
        el('p', '', '换句时短暂停顿很自然。这里记录停顿时间，供回听参考。'));
      for (const pause of analysis.pauses) {
        details.append(evidenceRow(pauseLabels[pause.kind] ?? '停顿',
          pause.start_seconds.toFixed(2) + '–' + pause.end_seconds.toFixed(2) + ' 秒 · 持续 ' + pause.duration_seconds.toFixed(2) + ' 秒',
          pause.audio_url, undefined, details));
      }
      reports.append(details);
    }
    if (analysis?.status === 'unavailable') reports.append(el('p', 'muted', '本次停顿分析暂不可用。'));
    if (analysis?.status === 'no_reliable_speech') reports.append(el('p', 'muted', '可用于停顿分析的语音不足。'));
    const summary = retrySummary(first, activeReport);
    if (summary) {
      findings.append(el('p', 'retry-summary', '原始识别对照 · ' + summary));
      if (first.findings?.some(f => f.user_disputed) || activeReport.findings?.some(f => f.user_disputed)) {
        findings.append(el('p', 'muted', '对照保留原始转写结果，包含手动标记的误识别。请以回听为准。'));
      }
    }
    for (const comparison of summary ? activeReport.comparison : []) {
      const word = comparison.expected;
      const status = retryLabels[comparison.retry_status] ?? '待复核';
      findings.append(evidenceRow('首读 · ' + word, findingLabels[comparison.first_status], comparison.first_context_audio_url));
      const row = evidenceRow('重读 · ' + word, status, comparison.retry_context_audio_url);
      const target = demoWords.find(w => w.start === comparison.start_offset && w.text === word);
      demoAction(row, target, '听单词示范');
      if (target && comparison.first_context_audio_url && comparison.retry_context_audio_url && !article.deleted) {
        const compare = button('连听首读、示范和重读', 'play', 'button secondary slim compare-clips');
        compare.addEventListener('click', () => playClip(comparison.first_context_audio_url,
          '1 / 3 · 首读上下文 · ' + word, undefined, evidence, [
            { url: wordDemoUrl(article, target, voiceSelect.value), label: '2 / 3 · 0.75 倍单词示范 · ' + word, rate: 0.75 },
            { url: comparison.retry_context_audio_url, label: '3 / 3 · 重读上下文 · ' + word },
          ]));
        row.append(compare);
      }
      findings.append(row);
    }
    acoustic = acousticPanel(activeReport, { words: demoWords, coach });
    aside.append(acoustic.section);
    if (!article.deleted) aside.append(practice);
    aside.append(evidence);
    paintText();
    if (markers.length) {
      const locate = button('在原文核听', 'target', 'button secondary slim locate-review');
      locate.addEventListener('click', () => {
        markers[0].focus();
        markers[0].click();
      });
      findings.insertBefore(locate, transcript);
    }
  }

  recorder = makeRecorder({
    target() {
      if (!retryTarget) return { articleId: article.article_id, versionId: article.version_id, ...firstRange };
      if (retryTarget.kind === 'sentence') return { firstAttemptId: first.attempt_id, sentenceId: retryTarget.id };
      return { firstAttemptId: first.attempt_id, retrySegmentId: retryTarget.id };
    },
    blockMessage: () => {
      syncFirstRange();
      return article.purged ? '文章已彻底删除，仅保留历史报告和原声。' : article.deleted ? '这篇文章已移到「已删除」。恢复文章后即可继续练习。'
      : readingTokens === 0 ? '这个范围没有可评测的词或数字。' : readingTokens > 500
      ? '这个范围超过 500 个词或数字。请选择更小的首读范围。' : '';
    },
    onChange: updateActions, stopPlayback,
    onSaved(report) {
      setFocusMode(false);
      if (report.scope !== 'sentence') { first = report; retries = []; }
      else retries.push(report);
      activeReport = report;
      routeReport();
      renderReport();
      reports.querySelector('select')?.focus();
    },
  });
  recorder.panel.firstElementChild.after(firstPanel);
  left.append(recorder.panel);
  track({
    dirty: recorder.dirty, busy: recorder.busy,
    close() { reviewRequest?.abort(); acoustic?.close(); stopPlayback(); cancelAnimationFrame(frame); recorder.close(); },
  });
  setMode('follow');
  const saved = route.action === 'listen' && !retryTarget ? lastDemo() : null;
  const resume = saved?.article === article.article_id && saved.version === article.version_id && scopeOptions.includes(saved.scope);
  if (resume) {
    scope = saved.scope;
    if (scope === 'sentence') selectedSegment = article.retry_segments.find(s => s.id === saved.id) ?? selectedSegment;
    if (scope === 'word' && demoWords.some(w => w.id === saved.id)) wordSelect.value = String(saved.id);
    if (scope === 'paragraph' && paragraphs.some(p => String(p.id) === saved.paragraph)) paragraphSelect.value = saved.paragraph;
  }
  changeDemo(selectedSegment);
  if (resume) moveDemo(demoQueue.findIndex(part => part.id === saved.id));
  renderReport();
  if (route.action === 'record') {
    recorder.panel.scrollIntoView({ block: 'center' });
    recorder.focus();
  } else if (route.action === 'retry' && retryChoice?.isConnected) {
    retryChoice.scrollIntoView({ block: 'center' });
    retryChoice.focus();
  }
}
