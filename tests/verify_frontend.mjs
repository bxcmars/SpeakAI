import assert from 'node:assert/strict';
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import { closeSync, copyFileSync, existsSync, mkdirSync, openSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { dirname, join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const args = process.argv.slice(2);
const officialOnly = args.includes('--only-official');
const [shell, edge, firstFile, retryFile, shortManifest] = args.filter(arg => arg !== '--only-official').map(path => resolve(path));
if (!retryFile || (officialOnly && !shortManifest)) {
  throw new Error('Usage: node tests/verify_frontend.mjs <pwsh> <Edge> <R02.wav> <R08.wav> [SpeechOcean762 manifest] [--only-official]');
}

const root = process.cwd();
const evidence = join(root, 'local', 'cache', 'app', 'frontend-' + Date.now());
const data = join(evidence, 'data');
mkdirSync(data, { recursive: true });
const phoneModels = join(root, 'local/models/pronunciation');
if (existsSync(join(phoneModels, 'ctc/hubert-base-phoneme-en-onnx/hubert_phoneme_int8.onnx'))) {
  mkdirSync(join(data, 'models'));
  symlinkSync(phoneModels, join(data, 'models', 'pronunciation'), 'junction');
}
const shortCalibration = join(root, 'local/data/pronunciation/short-sentence-calibration.json');
const shortRelease = shortManifest && existsSync(shortCalibration) ? JSON.parse(readFileSync(shortCalibration, 'utf8')) : null;
if (shortRelease) {
  const calibrationDirectory = join(data, 'data', 'pronunciation');
  mkdirSync(calibrationDirectory, { recursive: true });
  copyFileSync(shortCalibration, join(calibrationDirectory, 'short-sentence-calibration.json'));
}

const socket = createServer();
await new Promise(resolve => socket.listen(0, '127.0.0.1', resolve));
const port = socket.address().port;
await new Promise(resolve => socket.close(resolve));
const base = 'http://127.0.0.1:' + port;

const targetText = 'I usually read aloud after class.\n\nIt helps me notice the words I miss.';
const file = join(evidence, 'The Reading Habit.txt');
writeFileSync(file, targetText);
const fixtures = JSON.parse(execFileSync('python', ['-B', 'tests/document_fixtures.py'], { encoding: 'utf8' }));
for (const [name, content] of Object.entries(fixtures)) writeFileSync(join(evidence, name), Buffer.from(content, 'base64'));
const env = {
  ...process.env,
  SPEAKAI_LOCAL_DIR: data,
  SPEAKAI_DB_PATH: join(data, 'speakai.sqlite3'),
  SPEAKAI_ASR_ENGINE: 'faster-whisper',
  SPEAKAI_ASR_MODEL: join(root, 'local/models/asr/faster-whisper-base.en'),
  SPEAKAI_KOKORO_DIR: join(root, 'local/models/tts/kokoro'),
};

function start(executable, args, logfile, extra = {}) {
  const log = openSync(join(evidence, logfile), 'w');
  try {
    const process = spawn(executable, args, { cwd: root, windowsHide: true, stdio: ['ignore', log, log], ...extra });
    process.on('error', error => console.error(error.message));
    return process;
  } finally {
    closeSync(log);
  }
}
function stop(process) {
  if (process?.pid && process.exitCode === null) {
    spawnSync('taskkill.exe', ['/PID', String(process.pid), '/T', '/F'], { windowsHide: true });
  }
}

async function until(check, description, timeout = 20000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    const value = await check();
    if (value) return value;
    await delay(120);
  }
  throw new Error('Timed out waiting for ' + description);
}
async function server(label) {
  const process = start(shell, ['-NoProfile', '-File', join(root, 'tests/start-fixture.ps1'), '-Port', String(port)], label + '.log', { env });
  try {
    await until(async () => (await fetch(base + '/api/health').catch(() => null))?.ok, 'service health');
    return process;
  } catch (error) {
    stop(process);
    throw error;
  }
}

async function browser(label, audioFile, run) {
  const profile = join(evidence, label);
  const process = start(edge, [
    '--headless=new', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
    '--disable-component-update', '--mute-audio', '--autoplay-policy=no-user-gesture-required',
    '--remote-debugging-port=0', '--user-data-dir=' + profile,
    '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
    '--use-file-for-fake-audio-capture=' + audioFile + '%noloop', base + (label === 'first' ? '/app/' : '/app/#library'),
  ], label + '.log');
  let ws;
  const errors = [];
  try {
    const portFile = join(profile, 'DevToolsActivePort');
    await until(() => existsSync(portFile), 'Edge debugging port');
    const debug = 'http://127.0.0.1:' + readFileSync(portFile, 'utf8').split(/\r?\n/)[0];
    const page = await until(async () => (await (await fetch(debug + '/json/list')).json())
      .find(item => item.type === 'page' && item.url.startsWith(base)), 'SpeakAI page');
    const version = (await (await fetch(debug + '/json/version')).json()).Browser;
    ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', reject, { once: true });
    });
    let sequence = 0;
    const pending = new Map();
    ws.addEventListener('message', event => {
      const data = JSON.parse(event.data);
      if (data.method === 'Runtime.exceptionThrown') errors.push(data.params.exceptionDetails.text);
      if (data.method === 'Runtime.consoleAPICalled' && data.params.type === 'error') {
        errors.push(data.params.args.map(item => item.value ?? item.description).join(' '));
      }
      pending.get(data.id)?.(data);
    });
    const send = (method, params = {}) => new Promise((resolve, reject) => {
      const id = ++sequence;
      const timer = setTimeout(() => { pending.delete(id); reject(new Error('Edge timeout: ' + method)); }, 55000);
      pending.set(id, reply => {
        pending.delete(id);
        clearTimeout(timer);
        if (reply.error || reply.result?.exceptionDetails) reject(new Error(JSON.stringify(reply)));
        else resolve(reply.result);
      });
      ws.send(JSON.stringify({ id, method, params }));
    });
    await send('Runtime.enable');
    await send('Page.enable');
    const evaluate = async expression => (await send('Runtime.evaluate', {
      expression, returnByValue: true, userGesture: true, awaitPromise: true,
    })).result.value;
    const viewport = (width, height) => send('Emulation.setDeviceMetricsOverride', {
      width, height, deviceScaleFactor: 1, mobile: false,
    });
    const click = selector => evaluate('document.querySelector(' + JSON.stringify(selector) + ').click()');
    const has = selector => evaluate('Boolean(document.querySelector(' + JSON.stringify(selector) + '))');
    const waitFor = selector => until(() => has(selector), selector);
    const screenshot = async name => {
      const image = await send('Page.captureScreenshot', { format: 'png', fromSurface: true });
      writeFileSync(join(evidence, name + '.png'), Buffer.from(image.data, 'base64'));
    };
    async function confirm(expression, accept) {
      let handleDialog;
      const answered = new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Expected a browser confirmation')), 8000);
        handleDialog = event => {
          if (JSON.parse(event.data).method !== 'Page.javascriptDialogOpening') return;
          clearTimeout(timer);
          send('Page.handleJavaScriptDialog', { accept }).then(resolve, reject);
        };
        ws.addEventListener('message', handleDialog);
      });
      try {
        await Promise.all([evaluate(expression), answered]);
      } finally {
        ws.removeEventListener('message', handleDialog);
      }
    }
    async function keepDraftOnBack() {
      const originalRoute = await evaluate('location.hash');
      await confirm('history.back(); true', false);
      await until(() => evaluate('location.hash === ' + JSON.stringify(originalRoute)
        + ' && Boolean(document.querySelector(".draft-controls:not([hidden]) audio[src]"))'), 'restored draft after browser Back');
    }
    async function record(wait, pause) {
      await click('.record-main');
      await waitFor('.recorder.capturing');
      if (pause) {
        await click('.record-controls .quiet');
        assert.match(await evaluate('document.querySelector(".recorder-message").textContent'), /暂停/);
        await click('.record-controls .quiet');
      }
      await delay(wait);
      assert.ok(await has('.mic-level:not([hidden])'));
      await click('.record-main');
      await waitFor('.draft-controls:not([hidden]) audio[src]');
      if (pause) await keepDraftOnBack();
      await evaluate('document.querySelector(".draft-controls audio").play().then(() => true)');
      assert.ok(await has('.mic-level[hidden]'));
      await click('.draft-controls .primary');
      await waitFor('.report-content select[aria-label="查看朗读报告"]:not(:disabled)');
      return evaluate('document.querySelector(".report-content select").value');
    }
    const browserApi = { send, evaluate, viewport, click, has, waitFor, screenshot, record, confirm };
    const result = await run(browserApi);
    assert.deepEqual(errors, [], 'browser runtime and console errors');
    return { ...result, browser: version };
  } finally {
    ws?.close();
    stop(process);
  }
}

async function checkDiscardDraft(page) {
  await page.click('.record-main');
  await page.waitFor('.recorder.capturing');
  await delay(1300);
  await page.click('.record-main');
  await page.waitFor('.discard-draft:not([hidden])');
  const click = 'document.querySelector(".discard-draft").click()';
  await page.confirm(click, false);
  assert.ok(await page.has('.draft-controls:not([hidden]) audio[src]'));
  await page.confirm(click, true);
  await page.waitFor('.record-main:focus');
  assert.equal(await page.evaluate('document.querySelector(".record-time").value'), '00:00');
  assert.equal(await page.has('.draft-controls audio[src]'), false);
  assert.ok(await page.has('.discard-draft[hidden]'));
}

async function checkPhoneLayout(page, width) {
  const result = await page.evaluate(`(() => {
    const list = document.querySelector('.phone-groups');
    const compare = document.querySelector('.phone-comparison');
    const last = list.querySelector('.panel:last-child .sound-tile:last-child');
    const top = compare.getBoundingClientRect().top;
    const listTop = list.getBoundingClientRect().top;
    const player = compare.querySelector('audio');
    player.hidden = false;
    const stable = listTop === list.getBoundingClientRect().top;
    player.hidden = true;
    list.scrollTop = list.scrollHeight;
    last.click();
    return {
      fixed: stable && document.documentElement.scrollHeight <= innerHeight && top === compare.getBoundingClientRect().top,
      visible: last.getBoundingClientRect().bottom <= innerHeight && list.clientHeight > 0 && compare.clientHeight > 0,
      overflow: list.scrollHeight - list.clientHeight,
    };
  })()`);
  assert.ok(result.fixed && result.visible, width + 'px ' + JSON.stringify(result));
  if (width >= 1280) assert.equal(result.overflow, 0);
}

async function checkPhonemes(page) {
  assert.equal(await page.evaluate('document.querySelector("#primary-nav a:nth-child(2)").hash'), '#phonemes');
  await page.click('#primary-nav a[href="#phonemes"]');
  await page.waitFor('.phone-guide .sound-tile');
  assert.equal(await page.evaluate('document.querySelectorAll(".sound-tile").length'), 39);
  assert.equal(await page.evaluate('document.querySelectorAll(".phone-groups .panel:first-child .sound-tile").length'), 15);
  await page.click('.phone-guide .sound-card button');
  await until(() => page.evaluate('document.querySelector(".phone-guide audio")?.currentTime > 0'), 'local example');
  assert.equal(await page.evaluate('document.querySelector(".phone-guide audio").playbackRate'), 0.75);
  await page.click('.sound-tile');
  assert.ok(await page.has('.phone-guide audio[hidden]'));
  await page.evaluate('document.querySelectorAll(".phone-controls select").forEach(s => {s.selectedIndex = 1; s.dispatchEvent(new Event("change"));})');
  await page.click('.sound-card:nth-child(2) button');
  await until(() => page.evaluate('document.querySelector(".phone-guide audio").src.includes("british") && document.querySelector(".phone-guide audio").currentTime > 0'), 'British contrast');
  assert.equal(await page.evaluate('document.querySelector(".phone-guide audio").playbackRate'), 1);
  await page.click('.wordmark');
  await page.waitFor('.sample-article');
}

async function checkFixedRail(page, section) {
  await page.viewport(1280, 420);
  const result = await page.evaluate(`(() => {
    const rail = document.querySelector('.rail');
    const list = rail.querySelector('.rail-list');
    const top = node => node.getBoundingClientRect().top;
    const initial = top(rail);
    window.scrollTo(0, document.body.scrollHeight);
    const scrolled = window.scrollY;
    const after = top(rail);
    const button = top(rail.querySelector('.primary'));
    list.scrollTop = list.scrollHeight;
    const last = list.lastElementChild.getBoundingClientRect();
    const visible = last.bottom <= list.getBoundingClientRect().bottom + 1;
    const independent = button === top(rail.querySelector('.primary')) && window.scrollY === scrolled;
    const moved = list.scrollTop;
    window.scrollTo(0, 0);
    list.scrollTop = 0;
    return { initial, after, scrolled, visible, independent, moved };
  })()`);
  assert.ok(result.scrolled > 0, section + ' must have scrollable content');
  assert.equal(result.initial, 76);
  // Scroll offsets round to whole pixels at the bottom of a fractional-height grid.
  assert.equal(Math.round(result.after), result.initial);
  assert.ok(result.visible && result.independent);
  if (section === 'training') assert.ok(result.moved > 0);
}

async function checkRecordWidths(page) {
  for (const width of [1920, 1440]) {
    await page.viewport(width, 760);
    await page.click('#primary-nav a[href="#records"]');
    await page.waitFor('.record-row');
    const measure = () => page.evaluate(`(() => {
      const box = selector => document.querySelector(selector).getBoundingClientRect();
      return [box('.wordmark').left, box('.page-records .rail').left,
        box('.records-workspace').left, box('.records-workspace').width];
    })()`);
    const before = await measure();
    await page.click('.page-records .rail a[href="#records?view=compare"]');
    await page.waitFor('#comparison');
    const after = await measure();
    assert.deepEqual(after, before, 'Long and short pages must keep the header, rail and workspace aligned at ' + width);
  }
}

async function saveExample(title, body) {
  const response = await fetch(base + '/api/articles', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title, body }),
  });
  assert.equal(response.status, 201);
  return response.json();
}

async function verifyShortSentenceScoring() {
  const recordings = JSON.parse(readFileSync(shortManifest, 'utf8')).recordings.filter(record => record.split === 'train');
  const wordCount = record => record.reference.trim().split(/\s+/).length;
  const calibrationAxes = Object.keys(shortRelease?.models ?? {});
  const meanAccuracy = record => record.ratings.reduce((sum, rating) => sum + (rating.pronunciation_accuracy || 0), 0) / record.ratings.length;

  async function analyze(record) {
    const audio = resolve(dirname(shortManifest), record.wav);
    const reference = /[.!?]$/.test(record.reference) ? record.reference : record.reference + '.';
    const article = await saveExample('SpeechOcean762 acceptance', reference + '\n\nTry one more time.');
    const sentence = article.segments.find(segment => segment.kind === 'sentence');
    const upload = new FormData();
    upload.set('file', new Blob([readFileSync(audio)], { type: 'audio/wav' }), 'official-example.wav');
    upload.set('article_id', article.article_id);
    upload.set('version_id', article.version_id);
    const first = await fetch(base + '/api/attempts', { method: 'POST', body: upload });
    if (first.status === 422) return null;
    assert.equal(first.status, 201);
    const { attempt_id: firstId } = await first.json();
    upload.delete('article_id');
    upload.delete('version_id');
    upload.set('sentence_id', sentence.id);
    const retry = await fetch(base + '/api/attempts/' + firstId + '/retries', { method: 'POST', body: upload });
    assert.equal(retry.status, 201);
    const { attempt_id: id } = await retry.json();
    const response = await fetch(base + '/api/attempts/' + id + '/pronunciation', { method: 'POST' });
    assert.equal(response.status, 200);
    const result = await response.json();
    assert.equal(result.score_scope, 'short_sentence');
    return { id, firstId, audio, result, utterance: record.id, reference };
  }

  let fallback;
  for (const record of recordings.filter(item => wordCount(item) < 5).slice(0, 8)) {
    const analysis = await analyze(record);
    if (analysis && !analysis.result.scores && analysis.result.phones?.length) { fallback = analysis; break; }
  }
  assert.ok(fallback, 'real short recording showing the evidence fallback');
  const baseline = await fetch(base + '/api/attempts/' + fallback.firstId + '/pronunciation', { method: 'POST' });
  assert.equal(baseline.status, 200);
  const wholeArticle = await baseline.json();
  assert.equal(wholeArticle.score_scope, 'article');
  assert.equal(wholeArticle.scores, null);

  let scored;
  let missingCalibration;
  if (calibrationAxes.length) {
    const candidates = recordings.filter(record => wordCount(record) >= 6 && wordCount(record) <= 14)
      .sort((left, right) => meanAccuracy(right) - meanAccuracy(left));
    for (const record of candidates.slice(0, 40)) {
      const analysis = await analyze(record);
      if (analysis?.result.scores && (!scored || Object.keys(analysis.result.scores.basis).length > Object.keys(scored.result.scores.basis).length)) {
        scored = analysis;
        if (Object.keys(scored.result.scores.basis).length === calibrationAxes.length) break;
      }
    }
    assert.ok(scored, 'at least one saved recording can display enabled scores');
  } else {
    const supported = recordings.find(record => record.id === '013090179');
    if (supported) {
      missingCalibration = await analyze(supported);
      assert.equal(missingCalibration?.result.score_reason, 'short_sentence_calibration_required');
      assert.equal(missingCalibration.result.scores, null);
    }
  }

  return browser('official-short-sentence', fallback.audio, async page => {
    await page.viewport(1440, 900);
    await page.waitFor('.article-card');
    for (const [label, analysis] of [['fallback', fallback], ['without-calibration', missingCalibration], ['validated', scored]]) {
      if (!analysis) continue;
      await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + analysis.id));
      await until(() => page.evaluate('document.querySelector(".report-content select")?.value === '
        + JSON.stringify(analysis.id)), 'selected official short-sentence report');
      await page.waitFor('.acoustic-panel .acoustic-results p');
      const metrics = Object.keys(analysis.result.scores?.basis ?? {});
      assert.equal(await page.has('.acoustic-panel .radar-chart'), metrics.filter(axis => axis !== 'overall').length >= 3);
      if (metrics.length) {
        assert.equal(await page.evaluate('document.querySelectorAll(".acoustic-results .score-cell").length'), metrics.length);
      } else {
        assert.equal(await page.has('.acoustic-panel .score-grid'), false);
        assert.match(await page.evaluate('document.querySelector(".acoustic-panel").textContent'), /评分|分数/);
        await page.click('.acoustic-details summary');
        await page.click('.acoustic-details .finding button');
        await until(() => page.evaluate('document.querySelector(".acoustic-panel .clip-player")?.currentTime > 0'), 'real short phone replay');
        await page.click('.practice-cue summary');
        await page.click('.practice-cue button');
        await until(() => page.evaluate('Array.from(document.querySelectorAll(".acoustic-panel audio")).some(a => a.src.includes("/words/") && a.currentTime > 0)'), 'target demo');
      }
      if (label === 'without-calibration' && process.env.SPEAKAI_PRONUNCIADA_REFERENCE === '1') {
        await page.waitFor('.pronunciada-reference dd');
        assert.match(await page.evaluate('document.querySelector(".pronunciada-reference").textContent'), /学习参考.*短句发音准确度/);
        const preview = await (await fetch(base + '/api/attempts/' + analysis.id + '/pronunciada')).json();
        assert.equal(preview.dimensions.pronunciation_accuracy.tier, 'reference');
        assert.equal(preview.dimensions.overall.tier, 'unavailable');
        assert.equal(preview.raw, undefined);
        assert.equal(await page.has('.acoustic-panel .radar-chart'), false);
      }
      await page.evaluate('document.querySelector(".acoustic-details[open]")?.removeAttribute("open"); '
        + 'document.querySelector(".acoustic-panel").scrollIntoView({block: "center"}); true');
      await page.screenshot('official-short-' + label);
    }
    if (missingCalibration && process.env.SPEAKAI_PRONUNCIADA_REFERENCE === undefined
        && process.env.SPEAKAI_PRONUNCIADA_CACHE && !process.env.SPEAKAI_PRONUNCIADA_SHADOW) {
      const article = await saveExample('One sentence first reading', missingCalibration.reference);
      const body = new FormData();
      body.set('file', new Blob([readFileSync(missingCalibration.audio)], {type: 'audio/wav'}), 'short.wav');
      body.set('article_id', article.article_id);
      body.set('version_id', article.version_id);
      const first = await (await fetch(base + '/api/attempts', {method: 'POST', body})).json();
      assert.equal(first.scope, 'article');
      const path = base + '/api/attempts/' + first.attempt_id + '/pronunciada';
      await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + first.attempt_id));
      await until(() => page.evaluate('document.querySelector(".report-content select")?.value === '
        + JSON.stringify(first.attempt_id)), 'single-sentence first reading');
      await page.waitFor('.pronunciada-reference button');
      assert.equal((await (await fetch(path)).json()).reason, 'no_receipt');
      await page.click('.pronunciada-reference button');
      await page.waitFor('.pronunciada-reference dd');
      const preview = await (await fetch(path)).json();
      assert.equal(preview.origin, 'single_sentence_article');
      assert.equal(preview.dimensions.pronunciation_accuracy.tier, 'reference');
      assert.equal(preview.dimensions.overall.tier, 'unavailable');
      assert.equal(await page.has('.radar-chart'), false);
    }
    return { officialFallback: fallback.utterance, fallbackReason: fallback.result.score_reason,
      officialAwaitingCalibration: missingCalibration?.utterance,
      officialScored: scored?.utterance, displayedAxes: Object.keys(scored?.result.scores?.basis ?? {}) };
  });
}

async function verifyAmbiguousReading() {
  const source = process.env.SPEAKAI_ACCEPTANCE_CASES;
  if (!source) return {};
  const cases = JSON.parse(readFileSync(source, 'utf8').replace(/^\uFEFF/, '')).cases;
  const text = readFileSync(join(root, 'experiments/pronunciation/pronunciada-acceptance/short.txt'), 'utf8');
  const article = await saveExample('Pronunciada E2E Short', text);
  const file = key => join(root, 'local/audio/attempts', cases[key].attempt_id, 'reading.wav');
  async function upload(key, parent) {
    assert.match(cases[key].attempt_id, /^[a-f0-9]{32}$/);
    const body = new FormData();
    body.set('file', new Blob([readFileSync(file(key))], {type: 'audio/wav'}), key + '.wav');
    if (parent) body.set('sentence_id', article.segments.find(part => part.kind === 'sentence').id);
    else {
      body.set('article_id', article.article_id);
      body.set('version_id', article.version_id);
    }
    const response = await fetch(base + '/api/attempts' + (parent ? '/' + parent + '/retries' : ''), {method: 'POST', body});
    assert.equal(response.status, 201);
    return response.json();
  }
  const control = await upload('P01');
  const first = await upload('P02');
  const retry = await upload('P03', first.attempt_id);
  const wrong = await upload('P04');
  assert.ok(control.word_timings.some(word => word.text === 'fresh'));
  assert.ok(!first.word_timings.some(word => word.text === 'fresh'));
  const finding = first.findings.find(item => item.expected === 'fresh');
  assert.equal(finding.kind, 'alignment_review');
  assert.match(first.transcript, /fresh/i);
  assert.equal(retry.first_attempt_id, first.attempt_id);
  const item = retry.comparison.find(row => row.word_id === finding.word_id);
  assert.equal(item.retry_status, 'matched');
  assert.equal(item.first_context_audio_url, finding.audio_url);
  assert.ok(item.retry_context_audio_url.includes(retry.attempt_id));
  await verifyShadow([control, first, retry, wrong].map(row => row.attempt_id));
  if (process.env.SPEAKAI_PRONUNCIADA_REFERENCE === '1') {
    for (const row of [first, retry, wrong]) {
      const preview = await (await fetch(base + '/api/attempts/' + row.attempt_id + '/pronunciada')).json();
      assert.equal(preview.status, 'unavailable');
      assert.ok(Object.values(preview.dimensions).every(axis => !('score' in axis)));
    }
    const receipt = JSON.parse(readFileSync(join(data, 'reports/pronunciada/shadow', wrong.attempt_id + '.json'), 'utf8'));
    assert.ok(receipt.scoring.issues.includes('reference_mismatch'));
  }
  await browser('review-pair', file('P03'), async page => {
    await page.viewport(1540, 940);
    await page.waitFor('.article-card');
    for (const row of [first, retry]) {
      await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + row.attempt_id));
      await until(() => page.evaluate('document.querySelector(".report-content select")?.value === '
        + JSON.stringify(row.attempt_id)), 'paired report');
      if (row === first) {
        await page.click('.needs-review[aria-label*="fresh"]');
        await until(() => page.evaluate('document.querySelector(".word-review audio")?.src.endsWith('
          + JSON.stringify(finding.audio_url) + ') && document.querySelector(".word-review audio").currentTime > 0'), 'fresh exact context');
      }
      if (row === retry) assert.match(await page.evaluate('document.querySelector(".retry-summary").textContent'), /重读转写匹配 [1-9]/);
      await page.click('.integrity-panel > summary');
      const labels = row === first ? [['疑似漏读或词时间偏移，需核听', finding.audio_url]]
        : [['首读', item.first_context_audio_url], ['重读', item.retry_context_audio_url]];
      for (const [label, path] of labels) {
        const button = 'button[aria-label="回听 ' + label + ' · fresh"]';
        await page.waitFor(button);
        await page.click(button);
        await until(() => page.evaluate('Array.from(document.querySelectorAll(".clip-player")).some(a => a.src.endsWith('
          + JSON.stringify(path) + ') && a.currentTime > 0)'), label + ' clip');
        await page.evaluate('document.querySelector(' + JSON.stringify(button) + ').scrollIntoView({block:"center"})');
      }
      if (row === retry) {
        await page.click('.compare-clips');
        for (const path of [item.first_context_audio_url, '/words/', item.retry_context_audio_url]) {
          await until(() => page.evaluate('Array.from(document.querySelectorAll(".clip-player")).some(a => a.src.includes('
            + JSON.stringify(path) + ') && !a.paused && a.currentTime > 0)'), 'continuous comparison ' + path);
        }
      }
      await page.screenshot(row === first ? 'review-first' : 'review-retry');
    }
  });
  return {alignmentReview: {context: finding.context, retry: item.retry_word_time, clipsPlayed: 3}};
}

async function verifyLongArticle() {
  const file = process.env.SPEAKAI_ACCEPTANCE_LONG_WAV;
  if (!file) return {};
  const text = readFileSync(join(root, 'experiments/pronunciation/pronunciada-acceptance/article.txt'), 'utf8');
  const article = await saveExample('Natural long reading acceptance', text);
  const upload = new FormData();
  upload.set('file', new Blob([readFileSync(file)], {type: 'audio/wav'}), 'natural-long-reading.wav');
  upload.set('article_id', article.article_id);
  upload.set('version_id', article.version_id);
  const saved = await fetch(base + '/api/attempts', {method: 'POST', body: upload});
  assert.equal(saved.status, 201);
  const attempt = await saved.json();
  const sizes = [[1540, 940], [390, 844]];
  await browser('natural-long-article', file, async page => {
    await page.waitFor('.article-card');
    await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + attempt.attempt_id));
    await until(() => page.evaluate('document.querySelector(".report-content select")?.value === '
      + JSON.stringify(attempt.attempt_id)), 'natural long article report');
    if (process.env.SPEAKAI_PRONUNCIADA_REFERENCE === '1') {
      await page.waitFor('.pronunciada-reference dd');
      assert.match(await page.evaluate('document.querySelector(".pronunciada-reference").textContent'), /已评分片段包含 \d+ \/ \d+ 个原文词/);
      const preview = await (await fetch(base + '/api/attempts/' + attempt.attempt_id + '/pronunciada')).json();
      assert.equal(preview.scope, 'article');
      assert.ok(preview.coverage.covered_words / preview.coverage.target_words >= .70);
      assert.equal(await page.has('.acoustic-panel .radar-chart'), false);
    }
    for (const [width, height] of sizes) {
      await page.viewport(width, height);
      assert.equal(await page.evaluate('document.documentElement.scrollWidth > window.innerWidth'), false, width + 'px long report overflow');
    }
    await page.viewport(...sizes[0]);
    await page.evaluate('document.querySelector(".acoustic-panel").scrollIntoView(); true');
    await page.screenshot('natural-long-article');
  });
  return {naturalLongLayouts: sizes.map(size => size.join('×'))};
}

function recordAcceptance(result) {
  const summary = { ...result, evidence };
  writeFileSync(join(evidence, 'acceptance.json'), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary, null, 2));
}

async function verifyShadow(attemptIds) {
  if (process.env.SPEAKAI_PRONUNCIADA_SHADOW !== '1' && process.env.SPEAKAI_PRONUNCIADA_REFERENCE !== '1') return {};
  const shadowReceipts = [];
  for (const id of attemptIds) {
    const filename = join(data, 'reports', 'pronunciada', 'shadow', id + '.json');
    const receipt = await until(() => {
      if (!existsSync(filename)) return false;
      const row = JSON.parse(readFileSync(filename, 'utf8'));
      return row.status === 'queued' ? false : row;
    }, 'private shadow receipt ' + id, 90000);
    assert.equal(receipt.status, 'complete', JSON.stringify(receipt.scoring));
    assert.equal(receipt.model.engine_version, '1.3.0');
    assert.equal(receipt.model.precision, 'fp16');
    assert.equal(receipt.raw.words.length > 0, true);
    const published = await (await fetch(base + '/api/attempts/' + id)).json();
    assert.equal(published.raw, undefined);
    assert.equal(published.scoring, undefined);
    assert.equal(receipt.scope, published.scope);
    assert.equal(receipt.first_attempt_id, published.first_attempt_id ?? null);
    shadowReceipts.push({ scope: receipt.scope, status: receipt.scoring.status });
  }
  return { shadowReceipts };
}

if (officialOnly) {
  const officialApp = await server('start');
  try {
    recordAcceptance(await verifyShortSentenceScoring());
  } finally {
    stop(officialApp);
  }
  process.exit(0);
}

let app;
try {
  app = await server('start');
  const first = await browser('first', firstFile, async page => {
    await page.viewport(1672, 941);
    await page.waitFor('.sample-article');
    await page.screenshot('home-empty');
    await checkPhonemes(page);
    await page.click('.sample-article');
    assert.equal(await page.evaluate('document.querySelector("#editor textarea").value'), targetText);
    await page.click('#editor .dialog-actions button');
    await page.click('.quick-actions .primary');
    const { root } = await page.send('DOM.getDocument');
    const { nodeId } = await page.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#editor input[type=file]' });
    await page.send('DOM.setFileInputFiles', { nodeId, files: [join(evidence, 'lesson.DOCX')] });
    await page.click('.upload button');
    await until(() => page.evaluate('document.querySelector("#editor textarea").value.length > 0'), 'DOCX import preview');
    await page.send('DOM.setFileInputFiles', { nodeId, files: [join(evidence, 'lesson.pdf')] });
    await page.click('.upload button');
    await until(() => page.evaluate('document.querySelector(".form-message").textContent.includes("第 2 页")'), 'text PDF and skipped page');
    await page.send('DOM.setFileInputFiles', { nodeId, files: [join(evidence, 'scan.pdf')] });
    await page.click('.upload button');
    await until(() => page.evaluate('document.querySelector(".form-message").textContent.includes("提取失败")'), 'scanned PDF feedback');
    await page.send('DOM.setFileInputFiles', { nodeId, files: [file] });
    await page.click('.upload button');
    await until(() => page.evaluate('document.querySelector("#editor label.field input:not([type])").value === "The Reading Habit"'), 'TXT import title');
    assert.equal(await page.evaluate('document.querySelector("#editor textarea").value'), targetText);
    await page.click('.dialog-actions button[type=submit]');
    await page.waitFor('.reading-text');
    await page.click('#primary-nav a[href="#library"]');
    await page.waitFor('.article-card');
    await page.click('.article-card .icon-button');
    await page.waitFor('.article-card .icon-button[aria-pressed="true"]');
    await page.click('.wordmark[href="#home"]');
    await page.waitFor('.quick-record');
    await page.click('.quick-record');
    await page.waitFor('.reading-text');
    assert.ok(await page.has('.record-main:focus'));
    assert.equal(await page.evaluate('Array.from(document.querySelectorAll(".inline-word")).filter(node => node.tabIndex === 0).length'), 1);
    assert.equal(await page.evaluate('(() => {const word=document.querySelector(".inline-word");word.focus();word.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight",bubbles:true}));return document.activeElement.textContent;})()'), 'usually');
    await page.click('.reading-text button[aria-label="听单词示范 aloud"]');
    await until(() => page.evaluate('document.querySelector(".demo-area audio").src.includes("/words/") && document.querySelector(".demo-area audio").currentTime > 0'), 'tap word before recording');
    await page.click('.mode-switch button:last-child');
    assert.equal(await page.has('.reading-text button'), false);
    await page.click('.mode-switch button:first-child');
    await page.click('.demo-scope[value="sentence"]');
    assert.ok(await page.has('.demo-prev:disabled'));
    await page.click('.demo-next');
    assert.equal(await page.evaluate('document.querySelector(".demo-targets select:not([hidden])").selectedIndex'), 1);
    await page.click('.demo-prev');
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate('document.querySelector(".demo-area audio").currentTime > 0'), 'demo playback');
    const currentDemoWord = 'globalThis.CSS.highlights.get("speakai-demo-word")?.values().next().value?.toString() ?? ""';
    await until(() => page.evaluate('Boolean(' + currentDemoWord + ')'), 'highlight of a spoken demo word');
    const demoTrack = await page.evaluate(
      '(async () => (await fetch(document.querySelector(".demo-area audio").getAttribute("src").split("?")[0] + "-track")).json())()',
    );
    assert.deepEqual(demoTrack.words.map(word => word.text), ['I', 'usually', 'read', 'aloud', 'after', 'class']);
    await page.click('.demo-row .circle-button');
    const seekDemo = async word => {
      const timing = demoTrack.words.find(item => item.text === word);
      const seconds = (timing.start_seconds + timing.end_seconds) / 2;
      await page.evaluate('(() => { const seek = document.querySelector(".scrubber"); seek.value = ' + seconds
        + '; seek.dispatchEvent(new Event("input")); })()');
      await until(() => page.evaluate('(' + currentDemoWord + ') === ' + JSON.stringify(word)), 'seek to demo word ' + word);
      assert.equal(await page.evaluate('document.querySelector(".demo-area audio").paused'), true);
    };
    await seekDemo('aloud');
    await page.screenshot('demo-word-highlight');
    await seekDemo('class');
    await page.evaluate('const rate = document.querySelector(\'.demo-area select[aria-label="示范播放速度"]\'); rate.value = "0.75"; rate.dispatchEvent(new Event("change")); true');
    assert.equal(await page.evaluate('document.querySelector(".demo-area audio").playbackRate'), 0.75);
    await seekDemo('usually');
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate('(' + currentDemoWord + ') === "aloud"'), 'word highlight at 0.75×');
    await page.evaluate('const picker = document.querySelector(\'.demo-area select[aria-label="示范句段"]\'); picker.selectedIndex = 1; picker.dispatchEvent(new Event("change")); true');
    assert.equal(await page.evaluate(currentDemoWord), '', 'changing the selected sentence clears old demo highlights');
    await page.evaluate('window.realFetch = fetch; window.fetch = (url, opts) => String(url).endsWith("/demo-track") ? Promise.reject(new Error("offline")) : realFetch(url, opts); true');
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate('document.querySelector(".demo-area .inline-message").textContent.includes("准备失败")'), 'alignment failure hint');
    assert.ok(await page.evaluate('document.querySelector(".demo-area audio").paused'));
    await page.evaluate('window.fetch = realFetch; true');
    await page.evaluate('(() => { const request = globalThis.fetch; let release; const gate = new Promise(resolve => { release = resolve; });'
      + ' globalThis.fetch = (path, options) => String(path).endsWith("/demo-track") ? gate.then(() => request(path, options)) : request(path, options);'
      + ' globalThis.releaseTimingRequest = () => { globalThis.fetch = request; release(); }; })()');
    const demoTop = () => page.evaluate('document.querySelector(".demo-row").getBoundingClientRect().top');
    const initialTop = await demoTop();
    await page.click('.demo-row .circle-button');
    await until(() => page.has('.demo-area .inline-message:not(:empty)'), 'delayed loading hint');
    assert.equal(await demoTop(), initialTop);
    await delay(2200);
    assert.ok(await page.evaluate('document.querySelector(".demo-area audio").paused'), 'wait beyond the old timeout');
    assert.equal(await page.evaluate(currentDemoWord), '');
    await page.evaluate('globalThis.releaseTimingRequest()');
    await until(() => page.evaluate('("It helps me notice the words I miss".split(" ")).includes(' + currentDemoWord + ')'), 'matching late word timings');
    await checkDiscardDraft(page);
    assert.match(await page.evaluate('document.querySelector(".first-range span").textContent'), /句段 2/);
    await page.evaluate('document.querySelector(".first-range select").value = "article"; document.querySelector(".first-range select").dispatchEvent(new Event("change")); true');
    assert.match(await page.evaluate('document.querySelector(".first-range span").textContent'), /全文/);
    const id = await page.record(10600, true);
    assert.match(await page.evaluate('document.querySelector(".findings").textContent'), /疑似漏读 · aloud/);
    await page.click('.inline-word.needs-review');
    await until(() => page.evaluate('document.querySelector(".word-review audio")?.currentTime > 0'), 'inline context');
    assert.match(await page.evaluate('document.querySelector(".word-review strong").textContent'), /aloud.*疑似漏读/);
    await page.viewport(390, 844);
    assert.equal(await page.evaluate('document.documentElement.scrollWidth <= innerWidth'), true);
    await page.screenshot('mobile-review');
    await page.viewport(1440, 900);
    await page.click('.word-review .next-review');
    assert.doesNotMatch(await page.evaluate('document.querySelector(".word-review strong").textContent'), /aloud/);
    await page.click('.word-review .icon-button');
    assert.equal(await page.has('.integrity-panel[open]'), false);
    await page.waitFor('.acoustic-panel .correction-title');
    await page.waitFor('.feedback .retry-actions');
    await page.click('.integrity-panel > summary');
    await page.waitFor('.integrity-panel[open] .findings .finding');
    await page.click('.findings .finding .icon-button');
    await until(() => page.evaluate('document.querySelector(".clip-player").currentTime > 0'), 'omission excerpt playback');
    await page.click('.findings .dispute');
    await page.waitFor('.findings .dispute[aria-pressed="true"]');
    assert.equal((await (await fetch(base + '/api/attempts/' + id)).json()).findings[0].user_disputed, true);
    await page.click('.findings .dispute');
    await until(() => page.evaluate('document.querySelector(".findings .dispute").getAttribute("aria-pressed") === "false"'), 'undo recognition feedback');
    assert.equal(await page.has('.phone-guide'), false);
    await page.click('.findings .slow-compare');
    await until(() => page.evaluate('document.querySelector(".findings audio")?.playbackRate === 0.75 && !document.querySelector(".findings audio").paused'), 'slow demo');
    await until(() => page.evaluate('document.querySelector(".findings audio")?.src.includes("/findings/") && document.querySelector(".findings audio").currentTime > 0'), 'original context');
    assert.equal(await page.evaluate('document.querySelector(".findings audio").playbackRate'), 1);
    await page.waitFor('.acoustic-panel > button:not(:disabled)');
    await page.click('.acoustic-panel > button');
    await page.waitFor('.acoustic-panel .acoustic-results > p');
    const pronunciation = await (await fetch(base + '/api/attempts/' + id + '/pronunciation')).json();
    assert.equal(pronunciation.scores, null);
    if (existsSync(join(data, 'models', 'pronunciation'))) {
      assert.equal(pronunciation.status, 'evidence');
      assert.ok(pronunciation.phones.length > 0);
      await page.click('.acoustic-details summary');
      await page.click('.acoustic-details .finding button');
      await until(() => page.evaluate('document.querySelector(".acoustic-panel .clip-player")?.currentTime > 0'), 'phone excerpt replay');
    }
    await page.evaluate('history.back(); true');
    await page.waitFor('.today-retry');
    await page.evaluate('history.forward(); true');
    await page.waitFor('.findings .finding .slim');
    return { id, report: await (await fetch(base + '/api/attempts/' + id)).json() };
  });

  const retried = await browser('retry', retryFile, async page => {
    await page.waitFor('.article-card');
    await page.click('.wordmark[href="#home"]');
    await page.waitFor('.today-retry');
    await page.click('.today-retry');
    await page.waitFor('.retry-actions select:focus');
    await page.waitFor('.findings .finding .slim');
    await page.click('.integrity-panel > summary');
    await page.click('.findings .finding .slim');
    await page.waitFor('.target-bar:not([hidden])');
    const retryId = await page.record(6900, false);
    const report = await (await fetch(base + '/api/attempts/' + retryId)).json();
    assert.equal(await page.has('.integrity-panel[open]'), false);
    assert.equal(report.first_attempt_id, first.id);
    assert.equal(report.retry_segment_id, 0);
    assert.equal(await page.evaluate('new URLSearchParams(location.hash.split("?")[1]).get("attempt")'), retryId);
    await page.click('.wordmark[href="#home"]');
    await page.waitFor('.resume-practice');
    assert.equal(await page.evaluate('document.querySelector(".task-count").textContent'), '2 / 2 已完成');
    await page.click('.resume-practice');
    await page.waitFor('.target-bar:not([hidden])');
    assert.equal(await page.evaluate('document.querySelector(".report-content select").value'), retryId);
    return { retryId };
  });

  const comparisonUpload = new FormData();
  comparisonUpload.set('article_id', first.report.article_id);
  comparisonUpload.set('version_id', first.report.version_id);
  comparisonUpload.set('file', new Blob([readFileSync(firstFile)], { type: 'audio/wav' }), 'second-first.wav');
  const second = await fetch(base + '/api/attempts', { method: 'POST', body: comparisonUpload });
  assert.equal(second.status, 201);
  const secondId = (await second.json()).attempt_id;
  const continuous = await saveExample('The Power of Reading',
    'After class, I read aloud. It helps me notice the words I miss.\n\nI usually read aloud after class.');
  for (const [title, text] of [
    ['A Healthy Lifestyle', 'A healthy routine starts with simple choices. Walking regularly and leaving time to rest can make the day feel more balanced.'],
    ['The Digital Age', 'The internet makes it easy to encounter new ideas. A short break from the screen can also give us time to think about what we have learned.'],
    ['How to Build Confidence', 'Confidence grows when we practise small tasks. Clear feedback helps us decide which part to try again.'],
    ['The Value of Teamwork', 'People can share their different strengths while working on a project. Listening well makes it easier to find the next step together.'],
  ]) await saveExample(title, text);

  stop(app);
  // Place one measured recording on a prior day only in this isolated fixture database.
  const setFixtureDate = [
    'import sqlite3, sys',
    'from datetime import datetime, timedelta, timezone',
    'with sqlite3.connect(sys.argv[1]) as db:',
    '    db.execute("UPDATE attempts SET report = json_set(report, \'$.created_at\', ?) WHERE id = ?",',
    '               ((datetime.now(timezone.utc) - timedelta(days=2)).isoformat(), sys.argv[2]))',
  ].join('\n');
  execFileSync('python', ['-B', '-c', setFixtureDate, env.SPEAKAI_DB_PATH, secondId]);
  app = await server('restart');
  const checked = await browser('verified', firstFile, async page => {
    await page.waitFor('.article-card .icon-button[aria-pressed="true"]');
    await checkRecordWidths(page);
    await page.click('#primary-nav a[href="#library"]');
    await page.viewport(1672, 941);
    await page.waitFor('.article-card');
    assert.equal(await page.evaluate('document.querySelectorAll(".article-card").length'), 6);
    await page.evaluate('document.querySelector(".search-box input").value = "time to rest"; document.querySelector(".search-box input").dispatchEvent(new Event("input")); true');
    assert.equal(await page.evaluate('document.querySelector(".article-card h2").textContent'), 'A Healthy Lifestyle');
    await page.evaluate('document.querySelector(".search-box input").value = ""; document.querySelector(".search-box input").dispatchEvent(new Event("input")); true');
    await page.waitFor('.recent-reading');
    await page.screenshot('library');
    await page.click('.recent-reading');
    await until(() => page.evaluate('document.querySelector(".report-content select")?.value === ' + JSON.stringify(first.id)), 'most recent reading of same version');
    await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + first.id + '&segment=0'));
    await page.waitFor('.target-bar:not([hidden])');
    assert.equal(await page.evaluate('document.querySelector(".report-content select").options.length'), 2);
    await page.evaluate('document.querySelector(".report-content audio").play().then(() => true)');
    await until(() => page.evaluate('Boolean(document.querySelector(".inline-word[aria-current]"))'), 'word synchronization');
    await page.evaluate('document.querySelector(".report-content audio").pause()');
    await page.screenshot('training');
    const scroll = await page.evaluate(`(() => {
      const feedback = document.querySelector('.feedback');
      const positions = () => [window.scrollY, ...Array.from(document.querySelectorAll('.reader,.recorder'),
        node => node.getBoundingClientRect().top)];
      const before = positions();
      feedback.scrollTop = feedback.scrollHeight;
      const result = { before, after: positions(), distance: feedback.scrollTop };
      feedback.scrollTop = 0;
      return result;
    })()`);
    assert.ok(scroll.distance > 0, 'feedback scrolls independently');
    assert.deepEqual(scroll.after, scroll.before);
    await page.click('#primary-nav a[href="#records"]');
    await page.waitFor('.record-row');
    assert.equal(await page.evaluate('document.querySelectorAll(".record-row").length'), 2);
    await page.click('.record-kinds button:last-child');
    assert.equal(await page.evaluate('document.querySelectorAll(".record-row").length'), 1);
    assert.ok((await page.evaluate('document.querySelector(".record-row a").href')).includes(retried.retryId));
    const section = async (view, ready) => {
      await page.click('.page-records .rail a[href="#records?view=' + view + '"]');
      await page.waitFor(ready);
      assert.equal(await page.evaluate('document.querySelectorAll(".record-stats,#practice-insights,#word-bank,#comparison").length'), 1);
      assert.equal(await page.evaluate('document.querySelector(".page-records .rail [aria-current]").hash'), '#records?view=' + view);
    };
    await page.click('.record-row .record-practice');
    await page.waitFor('.insight-controls select:last-child');
    assert.equal(await page.evaluate('document.querySelector(".insight-controls select:last-child").value'), first.id);
    await page.click('.page-records .rail a[href="#records"]');
    await page.waitFor('.trend-plot canvas');
    await until(() => page.evaluate('document.querySelector(".trend-plot canvas").width > 300'), 'drawn history trend');
    assert.equal(await page.has('#practice-insights,#word-bank,#comparison'), false);
    await page.evaluate('window.scrollTo(0, document.body.scrollHeight)');
    assert.equal(await page.evaluate('document.querySelector(".page-records .rail").getBoundingClientRect().top'), 76);
    await page.screenshot('records');
    await section('practice', '.insight-controls');
    await page.click('.page-records .rail a[href="#records"]');
    await page.waitFor('.record-kinds');
    await page.click('.record-kinds button:last-child');
    await page.click('.record-row .record-practice');
    await page.waitFor('.insight-chart');
    await page.waitFor('.recommendation-list .finding a');
    assert.match(await page.evaluate('document.querySelector(".recommendation-list").textContent'), /疑似漏读/);
    await page.click('.mark-focus');
    await page.waitFor('.focus-task');
    await page.evaluate('(() => { const select = document.querySelector(".practice-heading select"); select.value="focus"; select.dispatchEvent(new Event("change")); })()');
    assert.equal(await page.evaluate('document.querySelectorAll(".recommendation-list .finding").length'), 1);
    await page.evaluate('document.querySelector(".practice-heading").scrollIntoView({block:"center"})');
    await page.screenshot('practice-focus');
    await page.click('.recommendation-list .finding button:last-child');
    await page.waitFor('.recommendation-list details summary');
    await page.click('.recommendation-list details summary');
    await page.click('.recommendation-list details .finding button:last-child');
    await until(() => page.evaluate('!document.querySelector(".recommendation-list details")'), 'restore saved task');
    await section('words', '.bank-row select');
    await page.evaluate('(() => { const s=document.querySelector(".bank-row select");s.value="mastered";s.dispatchEvent(new Event("change")); })()');
    await until(() => page.evaluate('document.querySelector("#word-bank [role=status]").textContent.includes("已掌握")'), 'save mastery');
    await page.waitFor('.bank-tasks summary');
    await page.click('.bank-row summary');
    await page.waitFor('.bank-example a');
    await page.evaluate('document.querySelector("#word-bank").scrollIntoView()');
    await page.screenshot('personal-words');
    await page.click('#primary-nav a[href="#library"]');
    await page.waitFor('.article-card');
    await page.click('#primary-nav a[href="#records"]');
    await section('words', '.bank-row select');
    assert.equal(await page.evaluate('document.querySelector(".bank-row select").value'), 'mastered');
    await page.click('.bank-tasks summary');
    await page.click('.bank-tasks button');
    await page.waitFor('.recommendation-list .focus-task');
    await page.viewport(390, 844);
    await section('words', '.bank-row select');
    await page.click('.bank-row summary');
    await page.waitFor('.bank-example a');
    assert.equal(await page.evaluate('document.querySelector("#word-bank").scrollWidth <= document.querySelector("#word-bank").clientWidth'), true);
    await page.viewport(1672, 941);
    await section('compare', '.comparison-form');
    assert.equal(await page.evaluate('new Set([...document.querySelectorAll(".comparison-form select")].slice(1).map(select => select.value)).size'), 2);
    await page.click('.comparison-form .primary');
    await page.waitFor('.comparison-metrics audio');
    assert.equal(await page.evaluate('document.querySelectorAll(".comparison-metrics audio").length'), 2);

    await page.click('#primary-nav a[href="#library"]');
    await page.waitFor('.article-card');
    const deletePracticed = 'Array.from(document.querySelectorAll(".article-card")).find(card => card.querySelector("h2")'
      + '.textContent === "The Reading Habit").querySelector(\'button[aria-label="删除文章"]\').click()';
    await page.confirm(deletePracticed, false);
    assert.equal(await page.evaluate('document.querySelectorAll(".article-card").length'), 6);
    await page.confirm(deletePracticed, true);
    await until(() => page.evaluate('document.querySelectorAll(".article-card").length === 5'), 'deleted article leaves active library');
    await page.click('#primary-nav a[href="#records"]');
    await page.waitFor('.record-row');
    assert.match(await page.evaluate('document.querySelector(".record-row").textContent'), /文章已删除/);
    await page.click('.record-row a');
    await page.waitFor('.record-main:disabled');
    assert.match(await page.evaluate('document.querySelector(".recorder").textContent'), /恢复文章后/);
    await page.click('#primary-nav a[href="#library"]');
    await page.waitFor('.article-card');
    await page.evaluate('Array.from(document.querySelectorAll(".rail-link")).find(button => button.textContent === "已删除").click()');
    await page.waitFor('.article-card .card-actions button');
    assert.match(await page.evaluate('document.querySelector(".article-card .card-actions").textContent'), /恢复文章/);
    await page.click('.article-card .card-actions button');
    await until(() => page.evaluate('document.querySelectorAll(".article-card").length === 0'), 'restored article leaves trash');
    await page.evaluate('Array.from(document.querySelectorAll(".rail-link")).find(button => button.textContent === "全部文章").click()');
    await until(() => page.evaluate('document.querySelectorAll(".article-card").length === 6'), 'restored article returns to active library');

    await page.evaluate('location.hash = ' + JSON.stringify('#training?article=' + continuous.article_id));
    await page.waitFor('.demo-area .demo-scope');
    async function selectDemo(label, value) {
      await page.evaluate('(() => { const field = document.querySelector(' + JSON.stringify('select[aria-label="' + label + '"]')
        + '); field.value = ' + JSON.stringify(String(value)) + '; field.dispatchEvent(new Event("change")); })()');
    }
    const sentences = continuous.segments.filter(segment => segment.kind === 'sentence');
    const demo = 'document.querySelector(".demo-area audio")';
    const playingSentence = id => demo + '.currentTime > 0 && !' + demo + '.paused && ' + demo
      + '.src.includes("/sentences/' + id + '/demo?") && ' + demo + '.src.includes("voice=british")';
    const queue = 'document.querySelector(\'select[aria-label="示范播放句段"]\')';
    await selectDemo('示范口音', 'british');
    await page.click('.demo-scope[value="paragraph"]');
    assert.equal(await page.evaluate(queue + '.options.length'), 2);
    assert.match(await page.evaluate(queue + '.options[0].textContent'), /After class, I read aloud/);
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate(playingSentence(sentences[0].id)), 'British demo of full sentence');
    assert.ok(await page.evaluate(demo + '.src.includes("continuous=true")'));
    await until(() => page.evaluate(playingSentence(sentences[1].id)), 'automatic paragraph continuation');
    assert.ok(await page.evaluate('!' + demo + '.src.includes("continuous=true")'));
    await until(() => page.evaluate(demo + '.ended'), 'end of selected paragraph');
    await page.click('.demo-scope[value="article"]');
    assert.equal(await page.evaluate(queue + '.options.length'), 3);
    await page.click('.demo-next');
    assert.equal(await page.evaluate(queue + '.selectedIndex'), 1);
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate(playingSentence(sentences[2].id)), 'automatic continuation to the next paragraph');
    await page.click('.demo-scope[value="word"]');
    const word = continuous.segments.find(segment => segment.kind === 'word' && segment.text === 'class');
    await selectDemo('示范单词', word.id);
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate(demo + '.currentTime > 0 && ' + demo + '.src.includes("/words/' + word.id + '/demo?voice=british")'
      + ' && globalThis.CSS.highlights.get("speakai-demo-word")?.values().next().value?.toString() === "class"'), 'standalone British word and highlight');

    await selectDemo('示范播放速度', '1.25');
    const fontSize = () => page.evaluate('parseFloat(getComputedStyle(document.querySelector(".reading-text")).fontSize)');
    const beforeSize = await fontSize();
    await page.click('.font-up');
    assert.equal(await fontSize(), beforeSize + 2);
    await page.click('.focus-toggle');
    assert.ok(await page.evaluate('[".rail", ".feedback"].every(s => !document.querySelector(s).offsetWidth) && document.querySelector(".recorder").offsetWidth > 0'));
    await page.click('.focus-toggle');
    assert.ok(await page.evaluate('document.querySelector(".feedback").offsetWidth > 0'));
    await page.click('.wordmark[href="#home"]');
    await page.waitFor('.resume-demo');
    await page.click('.resume-demo');
    await page.waitFor('.demo-scope[value="word"][aria-pressed="true"]');
    assert.equal(await page.evaluate('document.querySelector(`select[aria-label="示范单词"]`).value'), String(word.id));
    const layouts = [];
    for (const [width, height] of [[1440, 900], [1280, 800], [768, 900], [390, 844]]) {
      await page.viewport(width, height);
      for (const [section, ready] of [['home', '.resume-practice'], ['phonemes', '.sound-tile'], ['library', '.article-card'], ['training', '.reading-text'], ['records', '.record-row']]) {
        if (section === 'home') {
          assert.equal(await page.has('#primary-nav a[href="#home"]'), false);
          await page.click('.wordmark[href="#home"]');
        } else {
          if (width === 390) await page.click('#menu-toggle');
          await page.click('#primary-nav a[href="#' + section + '"]');
        }
        await page.waitFor(ready);
        if (section === 'phonemes') await checkPhoneLayout(page, width);
        const overflow = await page.evaluate('document.documentElement.scrollWidth > window.innerWidth');
        assert.equal(overflow, false, width + 'px ' + section + ' overflow');
        if (width === 1280 && ['library', 'training'].includes(section)) {
          await checkFixedRail(page, section);
          await page.viewport(width, height);
        }
        if (section === 'home') {
          await page.screenshot('home-' + width);
          await page.click('.month-switch button:first-child');
          await page.click('.month-switch button:last-child');
          assert.ok(await page.has('.month-grid [aria-current="date"][aria-pressed="true"]'));
        }
        layouts.push(width + '×' + height + ' ' + section);
        if (width === 390 && section === 'training') await page.screenshot('training-mobile');
      }
    }
    const long = await fetch(base + '/api/articles', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: 'Long article for preflight', body: 'reading '.repeat(501).trim() + '.\n\nI usually read aloud after class.' }),
    });
    assert.equal(long.status, 201);
    await page.evaluate('location.hash = ' + JSON.stringify('#training?article=' + (await long.json()).article_id));
    await page.waitFor('.first-range select');
    assert.match(await page.evaluate('document.querySelector(".first-range span").textContent'), /单词/);
    assert.ok(await page.has('.record-main:not(:disabled)'));
    await page.evaluate('document.querySelector(".first-range select").value = "article"; document.querySelector(".first-range select").dispatchEvent(new Event("change")); true');
    await page.waitFor('.record-main:disabled');
    assert.match(await page.evaluate('document.querySelector(".recorder").textContent'), /超过 500/);
    assert.ok(await page.has('.demo-scope[value="word"][aria-pressed="true"]'));
    for (const [label, value] of [['示范口音', 'british'], ['示范播放速度', '1.25']]) {
      assert.equal(await page.evaluate('document.querySelector(' + JSON.stringify('select[aria-label="' + label + '"]') + ').value'), value);
    }
    await page.click('.demo-scope[value="sentence"]');
    await page.evaluate('(() => { const picker = document.querySelector(\'.demo-area select[aria-label="示范句段"]\');'
      + ' picker.selectedIndex = picker.options.length - 1; picker.dispatchEvent(new Event("change")); })()');
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate('document.querySelector(".reading-text").scrollTop > 0'), 'demo word scrolls into the reading pane');

    const completeSentenceUpload = new FormData();
    completeSentenceUpload.set('article_id', continuous.article_id);
    completeSentenceUpload.set('version_id', continuous.version_id);
    completeSentenceUpload.set('file', new Blob([readFileSync(firstFile)], { type: 'audio/wav' }), 'complete-sentence-first.wav');
    const newFirst = await fetch(base + '/api/attempts', { method: 'POST', body: completeSentenceUpload });
    assert.equal(newFirst.status, 201);
    const completeSentenceFirst = await newFirst.json();
    await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + completeSentenceFirst.attempt_id));
    const retryPicker = '.retry-actions select[aria-label="重读范围"]';
    await page.waitFor(retryPicker);
    const completeSentence = sentences[0];
    const sentenceChoice = retryPicker + ' optgroup[label="完整句"] option[value="sentence:' + completeSentence.id + '"]';
    assert.equal(await page.evaluate('document.querySelector(' + JSON.stringify(sentenceChoice) + ').textContent'),
      'After class, I read aloud.');
    await page.evaluate('document.querySelector(' + JSON.stringify(retryPicker) + ').value = ' + JSON.stringify('sentence:' + completeSentence.id));
    await page.click('.retry-actions .primary');
    await page.waitFor('.target-bar:not([hidden])');
    assert.match(await page.evaluate('location.hash'), new RegExp('&sentence=' + completeSentence.id + '$'));
    const timeOrigin = await page.evaluate('performance.timeOrigin');
    await page.send('Page.reload');
    await until(() => page.evaluate('performance.timeOrigin > ' + timeOrigin).catch(() => false), 'complete sentence route reload');
    await page.waitFor('.target-bar:not([hidden])');
    assert.match(await page.evaluate('document.querySelector(".target-bar").textContent'), /完整句重读 · After class, I read aloud\./);
    assert.equal(await page.has('.demo-area select[aria-label="示范句段"]:not([hidden])'), false);
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate(demo + '.currentTime > 0 && new URL(' + demo + '.src).pathname.endsWith("/sentences/'
      + completeSentence.id + '/demo")'), 'complete sentence retry demo');
    const completeRetryId = await page.record(6600, false);
    const completeRetry = await (await fetch(base + '/api/attempts/' + completeRetryId)).json();
    assert.equal(completeRetry.first_attempt_id, completeSentenceFirst.attempt_id);
    assert.equal(completeRetry.scope, 'sentence');
    assert.equal(completeRetry.sentence_id, completeSentence.id);
    assert.equal(completeRetry.sentence_text, completeSentence.text);
    assert.deepEqual([completeRetry.start_offset, completeRetry.end_offset], [completeSentence.start, completeSentence.end]);
    assert.equal(completeRetry.retry_segment_id, undefined);
    await page.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
    await page.send('Emulation.setDeviceMetricsOverride', { width: 360, height: 640, mobile: true, deviceScaleFactor: 2 });
    await page.evaluate('window.Highlight = undefined; location.hash = "#library"');
    await page.waitFor('.article-card');
    await page.evaluate('location.hash = ' + JSON.stringify('#training?article=' + continuous.article_id));
    await page.waitFor('.demo-row');
    const point = await page.evaluate(`(() => {
      const button = document.querySelector('.demo-row .circle-button');
      button.scrollIntoView({ block: 'nearest' });
      const rect = button.getBoundingClientRect();
      return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
    })()`);
    await page.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [point] });
    await page.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    await until(() => page.evaluate(`(() => {
      const word = document.querySelector('.reading-text .sentence-active.demo-current');
      if (!word) return false;
      const rect = word.getBoundingClientRect();
      return rect.top >= document.querySelector('.top').getBoundingClientRect().bottom &&
        rect.bottom <= innerHeight && getComputedStyle(word).backgroundColor === 'rgb(222, 215, 255)';
    })()`), 'visible word highlight on mobile without CSS Highlight');
    await page.waitFor('.demo-row');
    await until(() => page.evaluate('document.querySelector(".demo-area audio").ended'), 'mobile playback ended');
    assert.equal(await page.has('.demo-current'), false);
    return { layouts, completeRetryId };
  });
  const official = shortManifest ? await verifyShortSentenceScoring() : {};
  const naturalLong = await verifyLongArticle();
  const reviewed = await verifyAmbiguousReading();
  const shadowReport = await verifyShadow([first.id, retried.retryId, checked.completeRetryId]);
  const selected = await browser('selected', retryFile, async page => {
    await page.waitFor('.article-card');
    await page.evaluate('location.hash = ' + JSON.stringify('#training?article=' + first.report.article_id));
    await page.waitFor('.first-range select');
    await page.viewport(390, 844);
    await page.evaluate(`(() => {
      const [mode, part] = document.querySelectorAll('.first-range select');
      mode.value = 'segment';
      mode.dispatchEvent(new Event('change'));
      part.selectedIndex = 0;
      part.dispatchEvent(new Event('change'));
    })()`);
    assert.match(await page.evaluate('document.querySelector(".first-range span").textContent'), /句段 1.*I usually/);
    const id = await page.record(6900, false);
    const report = await (await fetch(base + '/api/attempts/' + id)).json();
    assert.equal(report.scope, 'selection');
    assert.equal(report.first_kind, 'segment');
    assert.equal(report.start_offset, 0);
    assert.ok(report.end_offset <= targetText.indexOf('It helps'));
    assert.ok(report.word_timings.length > 0);
    assert.ok(report.word_timings.every(w => w.end_offset <= report.end_offset));
    assert.equal(await page.evaluate('document.querySelectorAll(".retry-actions optgroup option").length'), 2);
    assert.ok(await page.evaluate('document.documentElement.scrollWidth <= innerWidth'));
    return { id };
  });
  recordAcceptance({ selectedId: selected.id, firstId: first.id, ...retried, ...checked, ...official, ...naturalLong, ...reviewed, ...shadowReport });
} catch (error) {
  console.error('Browser acceptance evidence: ' + evidence);
  throw error;
} finally {
  stop(app);
}
