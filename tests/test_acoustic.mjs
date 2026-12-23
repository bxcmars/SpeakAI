import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';

const hooks = registerHooks({
  resolve(specifier, context, nextResolve) {
    const recording = new URL('../web/recording-check/recording.mjs', import.meta.url).href;
    return nextResolve(specifier === '/recording-check/recording.mjs' ? recording : specifier, context);
  },
});
const { acousticPanel } = await import('../web/app/acoustic.mjs');
hooks.deregister();

class Element extends EventTarget {
  constructor(tagName) {
    super();
    this.tagName = tagName;
    this.children = [];
    this.attributes = new Map();
    this.classList = new Set();
  }

  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(key, value) { this.attributes.set(key, String(value)); }
}

const basis = { source: 'independent_human_ratings' };

async function showReport(t, result, attempt = {}) {
  const previousDocument = globalThis.document;
  globalThis.document = {
    createElement: tag => new Element(tag),
    createElementNS: (_, tag) => new Element(tag),
    createTextNode: text => text,
  };
  t.after(() => {
    if (previousDocument === undefined) delete globalThis.document;
    else globalThis.document = previousDocument;
  });
  t.mock.method(globalThis, 'fetch', async url => {
    if (url.endsWith('/r003')) return Response.json(attempt.r003 || {status:'idle', engine:'R003.9'});
    assert.equal(url, '/api/attempts/current/pronunciation');
    return new Response(JSON.stringify({
      status: 'evidence', phones: [], scores: null, score_status: 'unavailable', ...result,
    }));
  });
  const panel = acousticPanel({ attempt_id: 'current', scope: 'sentence', ...attempt }, attempt.playClip ?? (() => {}));
  t.after(panel.close);
  assert.ok(panel.section.children.some(c => c.className === 'r003'));
  assert.ok(!panel.section.children.some(c => c.className === 'pronunciada-reference'));
  assert.ok(!globalThis.fetch.mock.calls.some(c => c.arguments[0].includes('/pronunciada')));
  await setImmediate();
  if (attempt.correction) return panel.section.children.find(child => child.className === 'r003-correction');
  if (attempt.r003) return panel.section.children.find(child => child.className === 'r003').children[1];
  return panel.section.children.find(child => child.className === 'acoustic-results');
}

const chart = report => report.children.find(child => child.classList.has('radar-chart'));
const chartLabels = graph => graph.children.filter(node => node.tagName === 'text').map(node => node.textContent);
const scoreLabels = report => report.children.find(child => child.tagName === 'dl')?.children
  .map(cell => cell.children.map(node => node.textContent));
const notes = report => report.children.filter(node => node.tagName === 'p').map(node => node.textContent).join(' ');

test('reports keep the R003 panel and phoneme evidence without a second scoring service', async t => {
  const formal = await showReport(t, {score_status: 'validated', score_scope: 'short_sentence',
    scores: {scope: 'short_sentence', calibration_id: 'article', overall: 89, basis: {overall: basis}}});
  assert.equal(scoreLabels(formal), undefined);
});

test('R003 cues use this attempt audio and skip invalid time windows', async t => {
  const playClip = t.mock.fn();
  const panel = await showReport(t, {}, {correction:true, playClip, r003:{
    status:'ready', engine:'R003.44', reference_score:87.04, replay:[
      {word:'read',seconds:[1.2,1.9]}, {word:'after',seconds:[2,1]},
    ],
  }});
  assert.equal(panel.children.length, 2);
  assert.match(notes(panel), /R003.*复听/);
  panel.children[1].onclick();
  assert.deepEqual(playClip.mock.calls[0].arguments, ['/api/attempts/current/audio#t=1.2,1.9', '复听 read', {word:'read',seconds:[1.2,1.9]}]);
});

test('no suggested replay differs from unavailable evidence', async t => {
  const r003 = {status:'ready', engine:'R003.9', reference_score:83, replay:[]};
  const panel = await showReport(t, {}, {correction:true, r003});
  assert.match(notes(panel), /已覆盖.*未发现/);
});

test('legacy score without evidence does not imply all words are correct', async t => {
  const r003 = {status:'ready', engine:'R003.44', reference_score:83};
  const panel = await showReport(t, {}, {correction:true, r003});
  assert.match(notes(panel), /缺少.*词级证据/);
});

test('an article without its own calibration still shows evidence coverage and playback', async t => {
  const report = await showReport(t, {
    score_scope: 'article', score_reason: 'article_calibration_required',
    coverage: { target_words: 4, words_with_evidence: 3 },
    phones: [{ word: 'read', expected_phone: 'r', start_seconds: 1, end_seconds: 1.2, audio_url: '/audio/phone' }],
  });
  assert.equal(Boolean(chart(report)), false);
  assert.doesNotMatch(notes(report), /校准|评分|分数/);
  assert.match(notes(report), /有音素证据 3 \/ 4 词/);
  const details = report.children.find(child => child.tagName === 'details');
  assert.equal(details.children[1].children[2].children[1].textContent, '回听音素');
});

test('an unscored report gives observed word rate, measured pauses without a second score explanation', async t => {
  const report = await showReport(t, {
    score_scope: 'short_sentence', score_reason: 'insufficient_acoustic_coverage',
    score_exclusions: ['insufficient_paired_phones', 'unknown_backend_code'],
  }, {
    recognized_words: [{ text: 'read' }, { text: 'out' }, { text: 'loud' }], duration_seconds: 6,
    pause_analysis: { status: 'measured', pauses: [{ duration_seconds: 0.38 }, { duration_seconds: 0.47 }] },
  });
  assert.match(notes(report), /识别词速 30\.0 词\/分钟/);
  assert.match(notes(report), /停顿总时长 0\.85 秒/);
  assert.doesNotMatch(notes(report), /音素证据不足|给出分数/);
  assert.doesNotMatch(notes(report), /unknown_backend_code/);
});

test('an unavailable pause measurement and a missing duration are omitted', async t => {
  const report = await showReport(t, {}, {
    recognized_words: [], duration_seconds: 0,
    pause_analysis: { status: 'unavailable', pauses: [] },
  });
  assert.doesNotMatch(notes(report), /识别词速|停顿总时长/);
});

test('a measured recording with no internal pauses reports zero seconds', async t => {
  const report = await showReport(t, {}, { pause_analysis: { status: 'measured', pauses: [] } });
  assert.match(notes(report), /停顿总时长 0\.00 秒/);
});

test('R003 starts off, explains evidence gaps and toggles only this recording', async t => {
  const previous = globalThis.document;
  globalThis.document = {createElement: tag => new Element(tag), createElementNS: (_, tag) => new Element(tag)};
  t.after(() => { globalThis.document = previous; });
  const {scorePanel} = await import('../web/app/r003.mjs');
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    calls.push([url, options.method]);
    return Response.json({status:'ready', engine:'R003.9', reference_score:88.91,
      official_score:url.endsWith('=true') ? 88.91 : null});
  });
  const [bar, output] = scorePanel('a', new AbortController().signal).children;
  const toggle = bar.children[1].children[0];
  await setImmediate();
  assert.equal(toggle.checked, false);
  assert.match(bar.children[3].textContent, /缺部分独立验证和人工审查凭据/);
  for (const on of [true, false]) {
    toggle.checked = on;
    await toggle.onchange();
    assert.equal(toggle.checked, on);
    assert.match(output.children[0].textContent, on ? /正式综合分/ : /学习参考分/);
    assert.deepEqual(calls.at(-1), ['/api/attempts/a/r003?official=' + on, 'POST']);
  }
});

for (const official of [true, false]) {
  test('R003 four-axis radar requires opt-in, official=' + official, async t => {
    const output = await showReport(t, {}, {scope:'article', r003:{
      engine:'R003.44', status:'ready', reference_score:81, official_score:official ? 81 : null,
      dimensions:{accuracy:80, completion:99, fluency:76, prosody:82},
    }});
    assert.equal(Boolean(chart(output)), official);
    if (official) assert.deepEqual(chartLabels(chart(output)), ['准确度','完整度','流利度','韵律']);
  });
}
