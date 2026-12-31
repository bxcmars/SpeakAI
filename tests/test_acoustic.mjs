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
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    if (url.endsWith('/r003')) return Response.json(attempt.r003 || {status:'idle', engine:'R003.9'});
    if (url.endsWith('/edit-review')) return Response.json({items:attempt.extra});
    assert.equal(url, '/api/attempts/current/pronunciation');
    if (attempt.uncached && options.method !== 'POST') return Response.json({status:'not_analyzed'});
    return new Response(JSON.stringify({
      status: 'evidence', phones: [], scores: null, score_status: 'unavailable', ...result,
    }));
  });
  const panel = acousticPanel({ attempt_id: 'current', scope: 'sentence', ...attempt }, {words:attempt.words});
  t.after(panel.close);
  assert.ok(panel.section.children.some(c => c.className === 'r003'));
  assert.ok(!panel.section.children.some(c => c.className === 'pronunciada-reference'));
  assert.ok(!globalThis.fetch.mock.calls.some(c => c.arguments[0].includes('/pronunciada')));
  await setImmediate();
  if (attempt.correction) return panel.section.children.find(child => child.className === 'r003-correction');
  if (attempt.r003) return panel.section.children.find(child => child.className === 'r003').children[1];
  return panel.section;
}

const chart = report => report.children.find(child => child.classList.has('radar-chart'));
const chartLabels = graph => graph.children.filter(node => node.tagName === 'text').map(node => node.textContent);
const notes = report => report.children.filter(node => node.tagName === 'p').map(node => node.textContent).join(' ');

const cue = {word:'read',seconds:[1,2]};
const attempt = {correction:true, words:[{text:'read',start:0,end:4}],
  r003:{status:'ready', engine:'R003.9', reference_score:85, replay:[cue]}};
const phone = {start_offset:0,end_offset:4,quality:'candidate',expected_phone:'R',observed_phone:'L',
  start_seconds:1.1,end_seconds:1.3,audio_url:'/phone'};

test('automatic analysis combines only supported contrasts into one word', async t => {
  const panel = await showReport(t, {phones:[phone,phone,{...phone,expected_phone:'L'}]}, {...attempt,uncached:true});
  assert.equal(globalThis.fetch.mock.calls.length,3);
  assert.equal(globalThis.fetch.mock.calls.at(-1).arguments[1].method,'POST');
  assert.equal(panel.children.length,1);
  assert.equal(panel.children[0].children[0].textContent,'read');
  assert.equal(panel.children[0].children.length,2);
  assert.match(notes(panel.children[0]),/舌身向后收/);
});

for (const change of [{observed_phone:'R'},{start_offset:5},{start_seconds:3,end_seconds:4},
    {audio_url:null},{quality:'uncertain'},{expected_phone:'unknown'}]) {
  test('hide unsupported diagnoses ' + JSON.stringify(change), async t => {
    const panel = await showReport(t,{phones:[{...phone,...change}]},attempt);
    assert.match(notes(panel),/证据不足/);
    assert.equal(globalThis.fetch.mock.calls.length,2);
  });
}

test('no suggested replay differs from unavailable evidence', async t => {
  const r003 = {status:'ready', engine:'R003.9', reference_score:83, replay:[]};
  const panel = await showReport(t, {}, {correction:true, r003});
  assert.match(notes(panel), /没有需要重点练习/);
  assert.equal(globalThis.fetch.mock.calls.length,1);
});

test('legacy score without evidence does not imply all words are correct', async t => {
  const r003 = {status:'ready', engine:'R003.44', reference_score:83};
  const panel = await showReport(t, {}, {correction:true, r003});
  assert.match(notes(panel), /缺少.*发音证据/);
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

test('practice advice compares displayed scores and accounts for limited evidence', async () => {
  const {practiceAdvice} = await import('../web/app/r003.mjs');
  const axes = [['accuracy',86.2],['completion',99.9],['fluency',92.1],['prosody',89.3]];
  assert.match(practiceAdvice(axes, {}, 'us'), /完整度.*准确度.*「us」.*跟读/);
  for (const [key, pattern] of [['completion',/读全/],['fluency',/段内停顿/],['prosody',/语调/]]) {
    assert.match(practiceAdvice([[key,70],['accuracy',90]], {}, 'us'), pattern);
  }
  assert.match(practiceAdvice([], {coverage:[2,6]}), /局部参考.*分项不足/);
  assert.match(practiceAdvice([['accuracy',80.01],['prosody',80.02]], {}), /相同/);
  assert.match(practiceAdvice([], {}, 'read'), /「read」/);
});

test('multipath replay runs only on request and matches exact word offsets', async t => {
  const panel = await showReport(t, {}, {
    words:[{start:4,end:10,text:'thinks'}],
    extra:[{start:4,end:10,seconds:[1,2]}, {start:6,end:10,seconds:[1,2]}],
  });
  const [button,,output] = panel.children.at(-1).children;
  assert.ok(!fetch.mock.calls.some(c => c.arguments[0].endsWith('/edit-review')));
  await button.onclick();
  assert.equal(button.hidden, true);
  assert.equal(output.children.length, 1);
  assert.equal(output.children[0].children[0].textContent, 'thinks');
});
