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

async function showReport(t, result, attempt = {}, reference = undefined) {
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
    if (url.endsWith('/pronunciada')) return new Response(JSON.stringify(reference ?? { status: 'disabled' }));
    assert.equal(url, '/api/attempts/current/pronunciation');
    return new Response(JSON.stringify({
      status: 'evidence', phones: [], scores: null, score_status: 'unavailable', ...result,
    }));
  });
  const panel = acousticPanel({ attempt_id: 'current', scope: 'sentence', ...attempt }, () => {});
  t.after(panel.close);
  await setImmediate();
  if (attempt.r003) return panel.section.children.find(child => child.className === 'r003').children[1];
  return panel.section.children.find(child => child.className === (reference ? 'pronunciada-reference' : 'acoustic-results'));
}

const chart = report => report.children.find(child => child.classList.has('radar-chart'));
const chartLabels = graph => graph.children.filter(node => node.tagName === 'text').map(node => node.textContent);
const scoreLabels = report => report.children.find(child => child.tagName === 'dl')?.children
  .map(cell => cell.children.map(node => node.textContent));
const notes = report => report.children.filter(node => node.tagName === 'p').map(node => node.textContent).join(' ');

test('reference scores identify their scope and never create a formal radar', async t => {
  const reference = await showReport(t, {}, {scope: 'article'}, {status: 'ready', scope: 'article', method: 'covered_article_words_native_v2',
    coverage: {covered_words: 35, target_words: 50},
    dimensions: {pronunciation_accuracy: {tier: 'reference', score: 81}, overall: {tier: 'unavailable'}}});
  assert.match(notes(reference), /学习参考/);
  assert.match(notes(reference), /覆盖 70.0%/);
  assert.match(notes(reference), /35\s*\/\s*50/);
  assert.deepEqual(scoreLabels(reference), [['已覆盖片段的发音准确度', '81.0 / 100']]);
  assert.equal(Boolean(chart(reference)), false);
});

test('a withheld Pronunciada result shows a grounded reason without numerical scores', async t => {
  const reference = await showReport(t, {}, {}, {status: 'unavailable', scope: 'short_sentence', reason: 'reference_mismatch', dimensions: {}});
  assert.match(notes(reference), /原文/);
  assert.equal(scoreLabels(reference), undefined);
});

test('missing scope, method, coverage or formal basis cannot surface a score', async t => {
  for (const metadata of [{}, {scope: 'article', method: 'covered_article_words_native_v2'},
    {scope: 'article', method: 'covered_article_words_native_v2', coverage: {covered_words: 34, target_words: 50}},
    {scope: 'short_sentence', method: 'short_accuracy_affine_v1'},
    {scope: 'short_sentence', method: 'covered_article_words_native_v2'}]) {
    const reference = await showReport(t, {}, {scope: 'article'}, {status: 'ready', ...metadata,
      dimensions: {pronunciation_accuracy: {tier: 'reference', score: 80}}});
    assert.equal(scoreLabels(reference), undefined);
  }
  const formal = await showReport(t, {score_status: 'validated', score_scope: 'article',
    scores: {scope: 'article', calibration_id: 'article', overall: 89, basis: {overall: basis}}});
  assert.equal(scoreLabels(formal), undefined);
});

test('two eligible abilities and a calibrated overall score do not produce a radar chart', async t => {
  const report = await showReport(t, {
    score_scope: 'short_sentence', score_status: 'validated',
    scores: { scope: 'short_sentence', calibration_id: 'calibrated',
      pronunciation_accuracy: 84, overall: 78, dimensions: { vowels: 64, consonants: 93, fluency: 88 },
      basis: { pronunciation_accuracy: basis, overall: basis, vowels: basis, consonants: { source: 'asr' }, fluency: basis },
    },
  });
  assert.equal(Boolean(chart(report)), false);
  assert.deepEqual(scoreLabels(report), [['发音准确度', '84.0 / 100'], ['综合得分', '78.0 / 100'], ['元音', '64.0 / 100']]);
  assert.match(notes(report), /至少 3 项/);
});

test('the radar uses exactly three eligible axes and explains the excluded dimension', async t => {
  const report = await showReport(t, {
    score_scope: 'short_sentence', score_status: 'validated', score_axis_reasons: { overall: 'outside_feature_range' },
    scores: { scope: 'short_sentence', calibration_id: 'calibrated',
      pronunciation_accuracy: 84, overall: 101, dimensions: { vowels: 64, consonants: 93, prosody: 83 },
      basis: { pronunciation_accuracy: basis, overall: basis, vowels: basis, consonants: basis, prosody: basis },
    },
  });
  assert.deepEqual(chartLabels(chart(report)), ['发音准确度', '元音', '辅音']);
  assert.match(notes(report), /综合得分.*校准范围/);
});

test('the calibrated overall score is displayed separately from the three radar axes', async t => {
  const report = await showReport(t, {
    score_scope: 'short_sentence', score_status: 'validated',
    scores: { scope: 'short_sentence', calibration_id: 'calibrated',
      pronunciation_accuracy: 0, overall: 100, dimensions: { vowels: 64, consonants: 93 },
      basis: { pronunciation_accuracy: basis, overall: basis, vowels: basis, consonants: basis },
    },
  });
  assert.deepEqual(chartLabels(chart(report)), ['发音准确度', '元音', '辅音']);
  assert.deepEqual(scoreLabels(report), [
    ['发音准确度', '0.0 / 100'], ['综合得分', '100.0 / 100'], ['元音', '64.0 / 100'], ['辅音', '93.0 / 100'],
  ]);
});

test('non-numeric and out-of-range scores are omitted even with a calibration basis', async t => {
  const report = await showReport(t, {
    score_scope: 'short_sentence', score_status: 'validated',
    scores: { scope: 'short_sentence', calibration_id: 'calibrated',
      pronunciation_accuracy: '84', overall: -1, dimensions: { vowels: null, consonants: 101 },
      basis: { pronunciation_accuracy: basis, overall: basis, vowels: basis, consonants: basis },
    },
  });
  assert.equal(Boolean(chart(report)), false);
  assert.equal(scoreLabels(report), undefined);
  assert.match(notes(report), /暂无经过校准的发音分数/);
});

test('an article without its own calibration still shows evidence coverage and playback', async t => {
  const report = await showReport(t, {
    score_scope: 'article', score_reason: 'article_calibration_required',
    coverage: { target_words: 4, words_with_evidence: 3 },
    phones: [{ word: 'read', expected_phone: 'r', start_seconds: 1, end_seconds: 1.2, audio_url: '/audio/phone' }],
  });
  assert.equal(Boolean(chart(report)), false);
  assert.match(notes(report), /整篇.*校准/);
  assert.match(notes(report), /有音素证据 3 \/ 4 词/);
  const details = report.children.find(child => child.tagName === 'details');
  assert.equal(details.children[1].children[2].children[1].textContent, '回听音素');
});

test('an unvalidated result exposes the short-sentence calibration fallback', async t => {
  const report = await showReport(t, {
    score_scope: 'short_sentence', score_reason: 'short_sentence_calibration_required',
    scores: { scope: 'short_sentence', calibration_id: 'calibrated',
      pronunciation_accuracy: 84, overall: 78, dimensions: { vowels: 64, consonants: 93 },
      basis: { pronunciation_accuracy: basis, overall: basis, vowels: basis, consonants: basis },
    },
  });
  assert.equal(Boolean(chart(report)), false);
  assert.equal(scoreLabels(report), undefined);
  assert.match(notes(report), /短句.*校准/);
});

test('an out-of-scope report explains the complete sentence, word count and duration limits', async t => {
  const report = await showReport(t, { score_scope: 'short_sentence', score_reason: 'short_sentence_out_of_scope' });
  assert.match(notes(report), /完整句/);
  assert.match(notes(report), /20 个词或数字/);
  assert.match(notes(report), /15 秒/);
});

test('an unscored report gives observed word rate, measured pauses and evidence exclusions', async t => {
  const report = await showReport(t, {
    score_scope: 'short_sentence', score_reason: 'insufficient_acoustic_coverage',
    score_exclusions: ['insufficient_paired_phones', 'unknown_backend_code'],
  }, {
    recognized_words: [{ text: 'read' }, { text: 'out' }, { text: 'loud' }], duration_seconds: 6,
    pause_analysis: { status: 'measured', pauses: [{ duration_seconds: 0.38 }, { duration_seconds: 0.47 }] },
  });
  assert.match(notes(report), /识别词速 30\.0 词\/分钟/);
  assert.match(notes(report), /停顿总时长 0\.85 秒/);
  assert.match(notes(report), /配对的音素证据不足/);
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
