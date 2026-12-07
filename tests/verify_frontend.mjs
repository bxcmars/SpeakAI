import assert from 'node:assert/strict';
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const [shell, edge, firstFile, retryFile] = process.argv.slice(2).map(path => resolve(path));
if (!retryFile) throw new Error('Usage: node tests/verify_frontend.mjs <pwsh> <Edge> <R02.wav> <R08.wav>');

const root = process.cwd();
const evidence = join(root, 'local', 'cache', 'app', 'frontend-' + Date.now());
const data = join(evidence, 'data');
mkdirSync(data, { recursive: true });
const phoneModels = join(root, 'local/models/pronunciation');
if (existsSync(join(phoneModels, 'ctc/hubert-base-phoneme-en-onnx/hubert_phoneme_int8.onnx'))) {
  mkdirSync(join(data, 'models'));
  symlinkSync(phoneModels, join(data, 'models', 'pronunciation'), 'junction');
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
  const process = start(shell, ['-NoProfile', '-File', join(root, 'scripts/start-local.ps1'), '-Port', String(port)], label + '.log', { env });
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
    '--use-file-for-fake-audio-capture=' + audioFile + '%noloop', base + '/app/#library',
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
      await click('.record-main');
      await waitFor('.draft-controls:not([hidden]) audio[src]');
      if (pause) await keepDraftOnBack();
      await evaluate('document.querySelector(".draft-controls audio").play().then(() => true)');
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

async function saveExample(title, body) {
  const response = await fetch(base + '/api/articles', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title, body }),
  });
  assert.equal(response.status, 201);
  return response.json();
}

let app;
try {
  app = await server('start');
  const first = await browser('first', firstFile, async page => {
    await page.viewport(1672, 941);
    await page.waitFor('.article-grid .empty');
    await page.click('.rail > button.primary');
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
    await page.waitFor('.article-card');
    await page.click('.article-card .icon-button');
    assert.equal(await page.evaluate('document.querySelector(".article-card .icon-button").getAttribute("aria-pressed")'), 'true');
    await page.click('.article-card .primary');
    await page.waitFor('.reading-text');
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
    await page.evaluate('(() => { const request = globalThis.fetch; let release; const gate = new Promise(resolve => { release = resolve; });'
      + ' globalThis.fetch = (path, options) => String(path).endsWith("/demo-track") ? gate.then(() => request(path, options)) : request(path, options);'
      + ' globalThis.releaseTimingRequest = () => { globalThis.fetch = request; release(); }; })()');
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate('document.querySelector(".demo-area audio").currentTime > 0'), 'demo plays while alignment is waiting');
    assert.equal(await page.evaluate(currentDemoWord), '');
    await page.evaluate('globalThis.releaseTimingRequest()');
    await until(() => page.evaluate('("It helps me notice the words I miss".split(" ")).includes(' + currentDemoWord + ')'), 'matching late word timings');
    const id = await page.record(10600, true);
    assert.match(await page.evaluate('document.querySelector(".findings").textContent'), /疑似漏读 · aloud/);
    await page.click('.findings .finding .icon-button');
    await until(() => page.evaluate('document.querySelector(".clip-player").currentTime > 0'), 'omission excerpt playback');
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
    await page.waitFor('.article-card');
    await page.evaluate('history.forward(); true');
    await page.waitFor('.findings .finding .slim');
    return { id, report: await (await fetch(base + '/api/attempts/' + id)).json() };
  });

  const retried = await browser('retry', retryFile, async page => {
    await page.waitFor('.article-card');
    await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + first.id));
    await page.waitFor('.findings .finding .slim');
    await page.click('.findings .finding .slim');
    await page.waitFor('.target-bar:not([hidden])');
    const retryId = await page.record(6900, false);
    const report = await (await fetch(base + '/api/attempts/' + retryId)).json();
    assert.equal(report.first_attempt_id, first.id);
    assert.equal(report.retry_segment_id, 0);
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
    await page.viewport(1672, 941);
    await page.waitFor('.article-card');
    assert.equal(await page.evaluate('document.querySelectorAll(".article-card").length'), 6);
    await page.evaluate('document.querySelector(".search-box input").value = "time to rest"; document.querySelector(".search-box input").dispatchEvent(new Event("input")); true');
    assert.equal(await page.evaluate('document.querySelector(".article-card h2").textContent'), 'A Healthy Lifestyle');
    await page.evaluate('document.querySelector(".search-box input").value = ""; document.querySelector(".search-box input").dispatchEvent(new Event("input")); true');
    await page.screenshot('library');
    await page.evaluate('location.hash = ' + JSON.stringify('#training?attempt=' + first.id + '&segment=0'));
    await page.waitFor('.target-bar:not([hidden])');
    assert.equal(await page.evaluate('document.querySelector(".report-content select").options.length'), 2);
    await page.evaluate('document.querySelector(".report-content audio").play().then(() => true)');
    await until(() => page.evaluate('Boolean(document.querySelector(".inline-word[aria-current]"))'), 'word synchronization');
    await page.evaluate('document.querySelector(".report-content audio").pause()');
    await page.screenshot('training');
    await page.click('#primary-nav a[href="#records"]');
    await page.waitFor('.record-row');
    assert.equal(await page.evaluate('document.querySelectorAll(".record-row").length'), 2);
    await page.waitFor('.trend-plot canvas');
    await until(() => page.evaluate('document.querySelector(".trend-plot canvas").width > 300'), 'drawn history trend');
    await page.waitFor('.insight-chart');
    await page.waitFor('.recommendation-list .finding a');
    assert.match(await page.evaluate('document.querySelector(".recommendation-list").textContent'), /疑似漏读/);
    await page.screenshot('records');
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
    await page.waitFor('.demo-area select[aria-label="示范范围"]');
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
    await selectDemo('示范范围', 'paragraph');
    assert.equal(await page.evaluate(queue + '.options.length'), 2);
    assert.match(await page.evaluate(queue + '.options[0].textContent'), /After class, I read aloud/);
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate(playingSentence(sentences[0].id)), 'British demo of full sentence');
    await until(() => page.evaluate(playingSentence(sentences[1].id)), 'automatic paragraph continuation');
    await until(() => page.evaluate(demo + '.ended'), 'end of selected paragraph');
    await selectDemo('示范范围', 'article');
    assert.equal(await page.evaluate(queue + '.options.length'), 3);
    await selectDemo('示范播放句段', sentences[1].id);
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate(playingSentence(sentences[2].id)), 'automatic continuation to the next paragraph');
    await selectDemo('示范范围', 'word');
    const word = continuous.segments.find(segment => segment.kind === 'word' && segment.text === 'class');
    await selectDemo('示范单词', word.id);
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate(demo + '.currentTime > 0 && ' + demo + '.src.includes("/words/' + word.id + '/demo?voice=british")'
      + ' && globalThis.CSS.highlights.get("speakai-demo-word")?.values().next().value?.toString() === "class"'), 'standalone British word and highlight');

    const layouts = [];
    for (const [width, height] of [[1440, 900], [1280, 800], [768, 900], [390, 844]]) {
      await page.viewport(width, height);
      for (const [section, ready] of [['library', '.article-card'], ['training', '.reading-text'], ['records', '.record-row']]) {
        if (width === 390) await page.click('#menu-toggle');
        await page.click('#primary-nav a[href="#' + section + '"]');
        await page.waitFor(ready);
        const overflow = await page.evaluate('document.documentElement.scrollWidth > window.innerWidth');
        assert.equal(overflow, false, width + 'px ' + section + ' overflow');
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
    await page.waitFor('.record-main:disabled');
    assert.match(await page.evaluate('document.querySelector(".recorder").textContent'), /超过 500/);
    await page.evaluate('(() => { const picker = document.querySelector(\'.demo-area select[aria-label="示范句段"]\');'
      + ' picker.selectedIndex = picker.options.length - 1; picker.dispatchEvent(new Event("change")); })()');
    await page.click('.demo-row .circle-button');
    await until(() => page.evaluate('document.querySelector(".reading-text").scrollTop > 0'), 'demo word scrolls into the reading pane');
    return { layouts };
  });
  const summary = { firstId: first.id, ...retried, ...checked, evidence };
  writeFileSync(join(evidence, 'acceptance.json'), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary, null, 2));
} catch (error) {
  console.error('Browser acceptance evidence: ' + evidence);
  throw error;
} finally {
  stop(app);
}
