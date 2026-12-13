import assert from 'node:assert/strict';
import { spawn, spawnSync, execFileSync } from 'node:child_process';
import { closeSync, existsSync, linkSync, mkdirSync, openSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { basename, join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';

if (process.argv.length !== 6) {
  throw new Error('Usage: node tests/verify_browser_recording.mjs <PowerShell.exe> <browser.exe> <first.wav> <retry.wav>');
}

const [shell, browser, firstFixture, retryFixture] = process.argv.slice(2).map(path => resolve(path));
const root = process.cwd();
const run = join(root, 'local', 'cache', 'app', `browser-recording-${Date.now()}`);
const data = join(run, 'data');
const database = join(data, 'db', 'speakai.sqlite3');
const importFixtures = JSON.parse(execFileSync('python', ['-B', 'tests/document_fixtures.py'], { encoding: 'utf8' }));
const importedPdf = 'I usually read aloud after class.\n\nIt helps me notice the words I miss.';
const correctedArticle = 'I usually read aloud after class, It helps me notice the words I miss.';
for (const [directory, names] of Object.entries({
  'models/asr/faster-whisper-base.en': ['model.bin', 'config.json', 'tokenizer.json', 'vocabulary.txt'],
  'models/tts/kokoro': ['kokoro-v1.0.onnx', 'voices-v1.0.bin'],
})) {
  mkdirSync(join(data, directory), { recursive: true });
  for (const name of names) linkSync(join(root, 'local', directory, name), join(data, directory, name));
}

async function until(check, label, timeout = 15000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    const result = await check();
    if (result) return result;
    await sleep(100);
  }
  throw new Error(`Timed out waiting for ${label}`);
}

async function freePort() {
  const listener = createServer();
  await new Promise((resolve, reject) => listener.once('error', reject).listen(0, '127.0.0.1', resolve));
  const { port } = listener.address();
  await new Promise(resolve => listener.close(resolve));
  return port;
}

function launch(executable, args, log, env = process.env) {
  const fd = openSync(join(run, log), 'w');
  try {
    const child = spawn(executable, args, { cwd: root, windowsHide: true, stdio: ['ignore', fd, fd], env });
    child.on('error', error => console.error(error.message));
    return child;
  } finally {
    closeSync(fd);
  }
}

function stop(child) {
  if (child?.pid && child.exitCode === null) spawnSync('taskkill.exe', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
}

const port = await freePort();
const base = `http://127.0.0.1:${port}`;
async function startServer(label) {
  const child = launch(shell, ['-NoProfile', '-File', join(root, 'tests/start-fixture.ps1'), '-Port', String(port)],
    `${label}.log`, {
      ...process.env, SPEAKAI_LOCAL_DIR: data, SPEAKAI_DB_PATH: database, PYTHONIOENCODING: 'utf-8',
      SPEAKAI_ASR_ENGINE: 'faster-whisper', SPEAKAI_ASR_MODEL: join(data, 'models/asr/faster-whisper-base.en'),
      SPEAKAI_KOKORO_DIR: join(data, 'models/tts/kokoro'),
    });
  try {
    await until(async () => (await fetch(`${base}/api/health`).catch(() => null))?.ok, 'service health');
    return child;
  } catch (error) {
    stop(child);
    throw error;
  }
}

async function browserPage(label, url, audioPath, runSteps) {
  const profile = join(run, label);
  const child = launch(browser, [
    '--headless=new', '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
    '--disable-component-update', '--mute-audio', '--autoplay-policy=no-user-gesture-required',
    '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
    `--use-file-for-fake-audio-capture=${audioPath}%noloop`, url,
  ], `${label}.log`);
  let ws;
  try {
    const portFile = join(profile, 'DevToolsActivePort');
    await until(() => existsSync(portFile), 'browser debugging port');
    const debugPort = readFileSync(portFile, 'utf8').split(/\r?\n/)[0];
    const debugApi = `http://127.0.0.1:${debugPort}`;
    const page = await until(async () => {
      const targets = await (await fetch(`${debugApi}/json/list`)).json();
      return targets.find(item => item.type === 'page' && item.url.startsWith(base));
    }, 'recording page');
    const browserVersion = (await (await fetch(`${debugApi}/json/version`)).json()).Browser;
    ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', reject, { once: true });
    });
    let sequence = 0;
    const evaluate = expression => new Promise((resolve, reject) => {
      const id = ++sequence;
      const timer = setTimeout(() => {
        ws.removeEventListener('message', onMessage);
        reject(new Error(`Browser did not finish ${label}`));
      }, 65000);
      function onMessage(event) {
        const reply = JSON.parse(event.data);
        if (reply.id !== id) return;
        clearTimeout(timer);
        ws.removeEventListener('message', onMessage);
        if (reply.error || reply.result?.exceptionDetails) reject(new Error(JSON.stringify(reply)));
        else resolve(reply.result.result.value);
      }
      ws.addEventListener('message', onMessage);
      ws.send(JSON.stringify({ id, method: 'Runtime.evaluate', params: { expression, awaitPromise: true,
        returnByValue: true, userGesture: true } }));
    });
    await until(async () => {
      try {
        return await evaluate(`document.readyState === 'complete' && Boolean(document.getElementById('article-form'))`);
      } catch (error) {
        if (error.message.includes('Execution context was destroyed')) return false;
        throw error;
      }
    }, 'finished page navigation');
    return { ...(await runSteps(evaluate)), browserVersion };
  } finally {
    ws?.close();
    stop(child);
  }
}

const helpers = `
const node = id => document.getElementById(id);
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
const ready = async condition => {
  for (let i = 0; i < 250; i++) {
    if (condition()) return;
    await wait(100);
  }
  throw new Error(node('status')?.textContent || 'Page did not become ready');
};
const status = text => ready(() => node('status').textContent.includes(text));
const fixtures = ${JSON.stringify(importFixtures)};
function submitImport(filename) {
  const bytes = Uint8Array.from(atob(fixtures[filename]), char => char.charCodeAt(0));
  const transfer = new DataTransfer();
  transfer.items.add(new File([bytes], filename));
  const input = node('document-file');
  input.files = transfer.files;
  input.dispatchEvent(new Event('change'));
  if (node('preview-document').disabled) throw new Error('File selection did not enable import');
  node('preview-document').click();
}
`;
const pageUrl = `${base}/recording-check/`;
let server;
try {
  server = await startServer('first-start');
  const first = await browserPage('first-browser', pageUrl, firstFixture, evaluate => evaluate(`(async () => {
    ${helpers}
    await ready(() => !node('save-article').disabled && document.readyState === 'complete');
    const editor = node('article-form').elements;
    submitImport('utf8.txt');
    await status('已提取正文');
    if (editor.title.value !== 'utf8' || editor.body.value !== 'I usually read aloud after class.') throw new Error('TXT preview failed');
    submitImport('lesson.DOCX');
    await status('已提取正文');
    if (editor.title.value !== 'lesson' || !editor.body.value.includes('Reading\tReview')) throw new Error('DOCX preview failed');
    submitImport('lesson.pdf');
    await status('第 2 页没有可提取的文字');
    const pdfText = ${JSON.stringify(importedPdf)};
    if (editor.body.value !== pdfText || document.activeElement !== editor.body) throw new Error('PDF text or editing focus is wrong');
    submitImport('scan.pdf');
    await status('扫描件');
    if (editor.body.value !== pdfText || editor.title.value !== 'lesson') throw new Error('Failed preview erased the article draft');
    if ((await (await fetch('/api/articles')).json()).length || !node('recording-panel').hidden) {
      throw new Error('Preview created an article or enabled an unsaved recording target');
    }
    editor.body.value = ${JSON.stringify(correctedArticle)};
    node('save-article').click();
    await status('文章已保存');
    if (!node('existing-article').value) throw new Error('Saved version missing from article list');
    node('open-article').click();
    await status('文章已打开');
    await node('demo').play();
    node('record').click();
    await status('正在录音');
    if (!node('demo').paused) throw new Error('Demo still playing during recording');
    await wait(10900);
    node('pause').click();
    await status('录音已暂停');
    await wait(250);
    node('pause').click();
    await status('正在录音');
    await wait(300);
    node('stop').click();
    await status('请先试听，再提交');
    if (new URL(location.href).searchParams.has('first_attempt_id')) throw new Error('Saved before confirmation');
    await node('preview').play();
    node('preview').pause();
    const type = (await fetch(node('preview').src)).headers.get('content-type');
    node('submit').click();
    await status('已保存整篇首读录音和报告');
    if (!node('first-report').textContent.includes('识别模型 faster-whisper / base.en')) {
      throw new Error('First-reading report did not show its recognizer');
    }
    const id = new URL(location.href).searchParams.get('first_attempt_id');
    const report = await (await fetch('/api/attempts/' + id)).json();
    return { report, type, url: location.href, importFormats: ['TXT', 'DOCX', 'PDF'], skippedPdfPages: [2] };
  })()`));
  assert.match(first.type, /^audio\//);
  const finding = first.report.findings.find(item => item.expected === 'aloud');
  assert.equal(finding?.context?.text, 'read after', first.report.transcript);

  const retry = await browserPage('retry-browser', first.url, retryFixture, evaluate => evaluate(`(async () => {
    ${helpers}
    await status('已打开保存的朗读记录');
    if (node('article-form').elements.body.value !== ${JSON.stringify(correctedArticle)}) {
      throw new Error('Corrected import did not survive reopening');
    }
    await document.querySelector('audio[aria-label="aloud 相邻录音"]').play();
    node('retry-sentence').selectedIndex = 1;
    node('choose-retry').click();
    await status('已选重读句');
    if (node('target-text').textContent !== 'It helps me notice the words I miss.') throw new Error('Manual retry did not change to the second segment');
    document.querySelector('#first-report button[aria-label^="重读完整句段"]').click();
    await status('已选重读句');
    if (node('target-text').textContent !== 'I usually read aloud after class,') throw new Error('Finding retry target was not the full comma-delimited clause');
    if (!node('demo-sentence').disabled) throw new Error('Retry demo selection was not locked to the target sentence');
    if (!node('demo').getAttribute('src').endsWith('/retry-segments/0/demo')) throw new Error('Retry demo does not use the selected punctuation scope');
    if (new URL(location.href).searchParams.get('retry_segment_id') !== '0') throw new Error('Retry target missing from bookmark');
    node('record').click();
    await status('正在录音');
    await wait(7500);
    node('stop').click();
    await status('请先试听，再提交');
    const type = (await fetch(node('preview').src)).headers.get('content-type');
    node('submit').click();
    await status('已保存重读录音和报告');
    if (!node('retry-reports').textContent.includes('识别模型 faster-whisper / base.en')) {
      throw new Error('Retry report did not show its recognizer');
    }
    const id = new URL(location.href).searchParams.get('first_attempt_id');
    const reports = await (await fetch('/api/attempts/' + id + '/retries')).json();
    return { reports, type, url: location.href };
  })()`));
  assert.match(retry.type, /^audio\//);
  assert.equal(retry.reports.length, 1);
  const [attempt] = retry.reports;
  assert.equal(attempt.first_attempt_id, first.report.attempt_id);
  assert.equal(attempt.version_id, first.report.version_id);
  assert.equal(attempt.sentence_id, finding.sentence_id);
  assert.equal(attempt.retry_segment_id, 0);
  assert.equal(attempt.sentence_text, 'I usually read aloud after class,');
  assert.ok(attempt.word_timings.length > 0);
  assert.ok(attempt.word_timings.every(word => attempt.start_offset <= word.start_offset
    && word.end_offset <= attempt.end_offset));

  const articlePath = `${base}/api/articles/${first.report.article_id}`;
  const originalVersion = await (await fetch(`${articlePath}?version_id=${first.report.version_id}`)).json();
  const editResponse = await fetch(`${articlePath}/versions`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title: originalVersion.title, body: originalVersion.body.replace('class', 'school') }),
  });
  assert.equal(editResponse.status, 201);
  const revised = await editResponse.json();
  const anotherRecording = new FormData();
  anotherRecording.set('article_id', revised.article_id);
  anotherRecording.set('version_id', revised.version_id);
  anotherRecording.set('file', await (await fetch(base + first.report.audio_url)).blob(), 'reading.wav');
  const newerResponse = await fetch(`${base}/api/attempts`, { method: 'POST', body: anotherRecording });
  assert.equal(newerResponse.status, 201);
  const newer = await newerResponse.json();
  anotherRecording.set('file', new Blob([readFileSync(firstFixture)], { type: 'audio/wav' }), 'complete-sample.wav');
  const latestResponse = await fetch(`${base}/api/attempts`, { method: 'POST', body: anotherRecording });
  assert.equal(latestResponse.status, 201);
  const latestRecorded = await latestResponse.json();
  assert.notEqual(newer.duration_seconds, latestRecorded.duration_seconds);

  stop(server);
  server = await startServer('restart');
  const reopened = await browserPage('reopened-browser', retry.url, retryFixture, evaluate => evaluate(`(async () => {
    ${helpers}
    await status('已打开保存的朗读记录');
    const savedUrl = location.href;
    const editor = node('article-form').elements;
    if (editor.body.value !== ${JSON.stringify(correctedArticle)}) throw new Error('Corrected import did not survive restart');
    const previousTitle = editor.title.value;
    editor.title.value = 'Unsaved local edit';
    submitImport('utf8.txt');
    await status('已提取正文');
    if (!node('reports').hidden || !node('recording-panel').hidden || !node('record').disabled) {
      throw new Error('Saved recording target was exposed under an import draft');
    }
    node('discard-document').click();
    await status('已取消导入');
    if (node('reports').hidden || node('recording-panel').hidden || location.href !== savedUrl ||
        editor.title.value !== 'Unsaved local edit' || editor.body.value !== ${JSON.stringify(correctedArticle)}) {
      throw new Error('Cancel did not restore the prior reading, URL and editor text');
    }
    editor.title.value = previousTitle;
    const articles = await (await fetch('/api/articles')).json();
    if (articles.length !== 1 || articles[0].title !== previousTitle) throw new Error('Canceled import changed the article library');
    if (node('target-title').textContent !== '重读目标句子' || node('target-text').textContent !== 'I usually read aloud after class,') {
      throw new Error('Saved retry target did not survive reopening');
    }
    if (node('record').textContent !== '开始重读录音') throw new Error('Recording mode is not explicit');
    for (const label of ['完整首读', 'aloud 相邻录音', '重练 1 录音']) {
      const player = document.querySelector('audio[aria-label="' + label + '"]');
      if (!player) throw new Error('Missing ' + label);
      await player.play();
      player.pause();
    }
    const full = document.querySelector('audio[aria-label="完整首读"]');
    const firstText = document.querySelector('#first-report [data-word-playback]');
    const retryText = document.querySelector('#retry-reports [data-word-playback]');
    if (firstText.textContent !== 'I usually read aloud after class, It helps me notice the words I miss.' ||
        retryText.textContent !== 'I usually read aloud after class,') throw new Error('Original wording changed');
    const readButton = firstText.querySelector('button[aria-label="回听 read"]');
    if (!readButton || firstText.querySelector('button[aria-label="回听 aloud"]')) throw new Error('Unexpected timed words');
    const word = ${JSON.stringify(first.report.word_timings.find(word => word.text === 'read'))};
    full.currentTime = word.start_seconds + (word.end_seconds - word.start_seconds) / 4;
    await full.play();
    await ready(() => readButton.querySelector('mark') && !full.seeking);
    full.pause();
    await ready(() => !firstText.querySelector('mark'));
    readButton.click();
    const clip = document.querySelector('#first-report audio[aria-label="回听 read 的原声片段"]');
    await ready(() => !clip.paused && clip.readyState >= 2 && readButton.querySelector('mark'));
    if (new URL(clip.src).pathname !== word.audio_url) throw new Error('Wrong word replay URL');
    if (Math.abs(clip.duration - (word.context.end_sample - word.context.start_sample) / 16000) > 0.001) {
      throw new Error('Wrong word replay length');
    }
    await full.play();
    await ready(() => clip.paused);
    const later = ${JSON.stringify(first.report.word_timings.find(word => word.text === 'notice'))};
    const laterButton = firstText.querySelector('button[aria-label="回听 notice"]');
    full.currentTime = later.start_seconds + (later.end_seconds - later.start_seconds) / 4;
    await ready(() => laterButton.querySelector('mark') && !full.seeking);
    const retryWord = retryText.querySelector('button[aria-label="回听 read"]');
    retryWord.click();
    const retryClip = document.querySelector('#retry-reports audio[aria-label="回听 read 的原声片段"]');
    await ready(() => full.paused && !firstText.querySelector('mark') && retryWord.querySelector('mark') && !retryClip.paused);
    const omission = document.querySelector('audio[aria-label="aloud 相邻录音"]');
    await omission.play();
    await ready(() => retryClip.paused && !retryText.querySelector('mark'));
    omission.pause();
    const audioCount = document.querySelectorAll('#reports audio').length;
    node('return-first').click();
    if (node('target-title').textContent !== '整篇首读' || new URL(location.href).searchParams.has('retry_segment_id')) {
      throw new Error('Explicit switch did not clear the retry target');
    }
    return { audioCount, restoredRetry: true, restoredStateAfterImportCancel: true,
      wordPlayback: { text: word.text, replaySeconds: clip.duration, exclusiveAudio: true } };
  })()`));
  assert.ok(reopened.audioCount >= 3);
  const history = await browserPage('history-browser', pageUrl, retryFixture, async evaluate => {
    const waitForPage = (condition, label) => until(async () => {
      try {
        return await evaluate(condition);
      } catch (error) {
        if (error.message.includes('Execution context was destroyed')) return false;
        throw error;
      }
    }, label);
    const beforeOpening = await evaluate(`(async () => {
      ${helpers}
      await ready(() => !node('existing-article').disabled && node('existing-article').options.length > 1);
      const select = node('existing-article');
      select.value = ${JSON.stringify(`${revised.article_id}:${revised.version_id}`)};
      select.dispatchEvent(new Event('change'));
      node('open-practice-history').click();
      await ready(() => node('practice-history-list').querySelectorAll('a').length === 3);
      if (node('practice-history').hidden || !node('recording-panel').hidden) {
        throw new Error('Practice history should be available directly from the article picker');
      }
      const [latest, second, older] = node('practice-history-list').querySelectorAll('a');
      const latestUrl = new URL(latest.href);
      const secondUrl = new URL(second.href);
      const olderUrl = new URL(older.href);
      if (latestUrl.searchParams.get('first_attempt_id') !== ${JSON.stringify(latestRecorded.attempt_id)} ||
          !latest.textContent.includes('第 2 版') || !latest.parentElement.textContent.includes('重读 0 次') ||
          secondUrl.searchParams.get('first_attempt_id') !== ${JSON.stringify(newer.attempt_id)} ||
          !second.textContent.includes('第 2 版') || latest.getAttribute('aria-label') === second.getAttribute('aria-label') ||
          olderUrl.searchParams.get('first_attempt_id') !== ${JSON.stringify(first.report.attempt_id)} ||
          !older.textContent.includes('第 1 版') || !older.parentElement.textContent.includes('重读 1 次')) {
        throw new Error('Practice history versions, order or retry counts are wrong');
      }
      function selectComparison(id, value) {
        const input = node(id);
        input.value = value;
        input.dispatchEvent(new Event('change', { bubbles: true }));
      }
      selectComparison('comparison-baseline', ${JSON.stringify(newer.attempt_id)});
      selectComparison('comparison-candidate', ${JSON.stringify(latestRecorded.attempt_id)});
      node('compare-practice').click();
      await ready(() => node('practice-comparison-result').querySelector('table') && !node('compare-practice').disabled);
      const comparison = node('practice-comparison-result');
      const rows = comparison.querySelector('table').tBodies[0].rows;
      const durations = [...rows[0].querySelectorAll('td')].map(cell => cell.textContent);
      const wordCounts = [...rows[1].querySelectorAll('td')].map(cell => cell.textContent);
      const expectedDurations = ${JSON.stringify([newer.duration_seconds, latestRecorded.duration_seconds].map(value => value.toFixed(1)))};
      const expectedCounts = ${JSON.stringify([newer.recognized_words.length, latestRecorded.recognized_words.length].map(String))};
      if (String(durations) !== String(expectedDurations) || String(wordCounts) !== String(expectedCounts) ||
          !rows[2].textContent.includes('含停顿')) throw new Error('Comparison metrics do not match the saved reports');
      const comparisonAudio = [...comparison.querySelectorAll('audio')];
      const expectedAudio = ${JSON.stringify([newer.audio_url, latestRecorded.audio_url])};
      for (const [index, recording] of comparisonAudio.entries()) {
        if (new URL(recording.src).pathname !== expectedAudio[index]) throw new Error('Wrong comparison recording');
        await recording.play();
        recording.pause();
      }
      if (comparisonAudio.length !== 2) throw new Error('Missing comparison recording');
      const clipButton = comparison.querySelector('li button');
      if (!clipButton) throw new Error('Missing a playable excerpt for the comparison fixture');
      await comparisonAudio[0].play();
      clipButton.click();
      await ready(() => {
        const excerpt = comparison.querySelector('audio[aria-label^="回听"]');
        return excerpt?.readyState >= 2 && !excerpt.paused && comparisonAudio[0].paused;
      });
      selectComparison('comparison-candidate', ${JSON.stringify(first.report.attempt_id)});
      node('compare-practice').click();
      await ready(() => comparison.textContent.includes('不同文章版本') && !node('compare-practice').disabled);
      if (comparison.querySelector('table,audio')) throw new Error('Cross-version comparison exposed misleading figures');
      setTimeout(() => older.click(), 50);
      return { versions: [2, 2, 1], retryCounts: [0, 0, 1], distinctLabelsForRepeatedVersion: true,
        comparison: { durations, wordCounts, oldVersionRejected: true, bothRecordingsPlayed: true, inlineExcerptPlayed: true } };
    })()`);
    await waitForPage(`new URL(location.href).searchParams.get('first_attempt_id') ===
      ${JSON.stringify(first.report.attempt_id)} && document.getElementById('status')?.textContent.includes('已打开保存的朗读记录')`,
    'historical report navigation');
    await evaluate(`(async () => {
      const text = document.getElementById('article-form').elements.body.value;
      if (text !== ${JSON.stringify(correctedArticle)}) throw new Error('History reopened the latest article instead of the original version');
      for (const label of ['完整首读', '重练 1 录音']) {
        const player = document.querySelector('audio[aria-label="' + label + '"]');
        await player.play();
        player.pause();
      }
      const fields = new FormData();
      fields.set('file', await (await fetch(${JSON.stringify(attempt.audio_url)})).blob(), 'retry.wav');
      const saved = await fetch(${JSON.stringify(`/api/attempts/${first.report.attempt_id}/retries?retry_segment_id=0`)},
        { method: 'POST', body: fields });
      if (saved.status !== 201) throw new Error('Could not save a new retry before returning to history');
      setTimeout(() => window.history.back(), 50);
    })()`);
    await waitForPage(`new URL(location.href).searchParams.has('history_article_id') &&
      document.querySelector('#practice-history-list li:last-child')?.textContent.includes('重读 2 次')`,
    'updated history when navigating back');
    return { ...beforeOpening, originalAndRetryPlayable: true, refreshedRetryCountAfterBack: 2 };
  });
  const word = first.report.word_timings.find(item => item.text === 'read');
  const getWav = async path => {
    const response = await fetch(base + path);
    assert.equal(response.status, 200);
    assert.equal(response.headers.get('content-type'), 'audio/wav');
    const bytes = Buffer.from(await response.arrayBuffer());
    assert.equal(bytes.toString('ascii', 36, 40), 'data');
    assert.equal(bytes.readUInt32LE(24), 16_000);
    return bytes;
  };
  const fullWav = await getWav(first.report.audio_url);
  const wordWav = await getWav(word.audio_url);
  const { start_sample, end_sample } = word.context;
  assert.deepEqual(wordWav.subarray(44), fullWav.subarray(44 + start_sample * 2, 44 + end_sample * 2));
  const evidence = join(run, 'R02-read-context.wav');
  writeFileSync(evidence, wordWav);
  reopened.wordPlayback.evidence = evidence;
  const result = { commit: execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(), base,
    fixtures: [basename(firstFixture), basename(retryFixture)], first, retry, reopened, history };
  const output = join(run, 'acceptance.json');
  writeFileSync(output, JSON.stringify(result, null, 2));
  console.log(JSON.stringify({ browser: first.browserVersion, importFormats: first.importFormats,
    skippedPdfPages: first.skippedPdfPages, firstMime: first.type, retryMime: retry.type,
    firstTranscript: first.report.transcript, finding: finding.context, retryTranscript: attempt.transcript,
    retryComparison: attempt.comparison, reopened, history, output }, null, 2));
} finally {
  stop(server);
}
