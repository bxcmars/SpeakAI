import assert from 'node:assert/strict';
import test from 'node:test';
import { learningSummary, nextReview } from '../web/app/activity.mjs';
import { listeningRanges, replayTarget, practiceCue, retrySummary, targets, phoneLesson } from '../web/app/practice.mjs';
import { countReadingTokens, dailyDurations, findRetrySegment, parseRoute, partitionText, readingParts, routeFor } from '../web/app/model.mjs';

test('record subpages keep the selected first reading in a shareable URL', () => {
  assert.equal(parseRoute('#records').view, null);
  for (const view of ['practice', 'words', 'compare']) {
    const target = parseRoute(routeFor('records', { view, attempt: 'first' }));
    assert.equal(target.page, 'records');
    assert.equal(target.view, view);
    assert.equal(target.attempt, 'first');
  }
});

test('history routes preserve a retry segment at character offset zero', () => {
  assert.deepEqual(parseRoute('#training?article=2&attempt=old&segment=0'), {
    page: 'training', article: '2', attempt: 'old', segment: 0, sentence: null,
  });
  assert.equal(parseRoute('#training?segment=bad').segment, null);
});

test('training routes round-trip a complete sentence independently of punctuation segments', () => {
  const route = routeFor('training', { article: 2, attempt: 'first', sentence: 17 });
  assert.deepEqual(parseRoute(route), {
    page: 'training', article: '2', attempt: 'first', segment: null, sentence: 17,
  });
  for (const sentence of ['', '-1', '1.5', '9007199254740992']) {
    assert.equal(parseRoute('#training?sentence=' + sentence).sentence, null);
  }
});

test('word locations use Unicode characters, preserving punctuation, forms, and surrounding text', () => {
  const word = { start_offset: 2, end_offset: 7 };
  assert.deepEqual(partitionText(Array.from('📖 Read, aloud.'), 0, 14, [{ ...word, end_offset: 6 }]), [
    { text: '📖 ' }, { text: 'Read', item: { ...word, end_offset: 6 } }, { text: ', aloud.' },
  ]);
  assert.equal(findRetrySegment([{ id: 0, start: 0, end: 10 }], word)?.id, 0);
});

test('duration trends group valid recordings by local day and keep invalid timings out', () => {
  const first = new Date(2026, 11, 4, 10).toISOString();
  const next = new Date(2026, 11, 5, 10).toISOString();
  assert.deepEqual(dailyDurations([
    { created_at: next, duration_seconds: 17 }, { created_at: first, duration_seconds: 8 },
    { created_at: first, duration_seconds: 12 }, { created_at: first, duration_seconds: null },
  ]), [{ day: '2026-12-04', seconds: 20 }, { day: '2026-12-05', seconds: 17 }]);
});

test('a word can retain one clickable span across two retry segments', () => {
  const body = Array.from('Visit example.com today.');
  const word = { start_offset: 6, end_offset: 17 };
  const parts = readingParts(body, { start: 0, end: body.length }, [word], [{ start: 0, end: 14 }, { start: 14, end: 24 }]);
  assert.deepEqual(parts.find(part => part.item), { text: 'example.com', item: word, start: 6, end: 17 });
  assert.equal(parts.map(part => part.text).join(''), body.join(''));
});

test('recording preflight follows server tokens and exact retry boundaries', () => {
  const parts = [
    { kind: 'word', text: 'example.com', start: 6, end: 17 },
    { kind: 'word', text: 'don’t', start: 18, end: 23 },
    { kind: 'word', text: '𐐨-3', start: 24, end: 27 },
  ];
  assert.equal(countReadingTokens(parts), 5);
  assert.equal(countReadingTokens(parts, { start: 14, end: 24 }), 2);
  assert.equal(countReadingTokens(parts, { start: 26, end: 27 }), 1);
});

test('practice targets are dictionary cues and comparisons are tied to a first reading', () => {
  assert.match(practiceCue('TH'), /θ.*thin/);
  assert.equal(practiceCue('unknown'), null);
  const first = { attempt_id: 'first', article_id: 7, version_id: 5 };
  const retry = { scope: 'sentence', article_id: 7, version_id: 5, first_attempt_id: 'first',
    comparison: ['matched', 'unconfirmed', 'suspected_omission'].map(retry_status => ({ retry_status })) };
  assert.match(retrySummary(first, retry), /匹配 1 处.*疑似漏读 1 处.*待核听 1 处.*不能证明/);
  for (const change of [{version_id: 6}, {article_id: 3}, {first_attempt_id: 'other'}, {comparison: []}]) {
    assert.equal(retrySummary(first, { ...retry, ...change }), null);
  }
});

test('listening uses exact original offsets, keeps timings and never invents a word span', () => {
  const chars = Array.from('🎵 read read');
  const first = { start_offset: 2, end_offset: 6, audio_url: '/word' };
  const gap = { start_offset: 7, end_offset: 11, expected: 'read', kind: 'alignment_review', audio_url: '/context' };
  const report = { word_timings: [first], findings: [
    { ...gap, expected: 'wrong' }, { ...gap, audio_url: null }, { ...gap, ...first },
    { ...gap, kind: 'suspected_addition' }, gap, gap,
  ] };
  assert.deepEqual(listeningRanges(report, chars), [first, { start_offset: 7, end_offset: 11, finding: gap }]);
  assert.equal(report.word_timings.length, 1);
});

test('learning weeks start on local Monday and count each linked recording once', () => {
  const now = new Date(2026, 11, 14, 9);
  const entry = { article_id: 1, version_id: 2, duration_seconds: 5, attempt_id: 'first',
    created_at: new Date(2026, 11, 14, 0, 1).toISOString() };
  const retry = { ...entry, first_attempt_id: 'first', attempt_id: 'retry', segment_id: 0,
    created_at: new Date(2026, 11, 14, 0, 2).toISOString() };
  const summary = learningSummary([entry, retry,
    { ...entry, created_at: new Date(2026, 11, 13, 23, 59).toISOString() },
    { ...entry, created_at: 'bad' }, { ...entry, created_at: new Date(2026, 11, 15).toISOString() }], now);
  assert.deepEqual(summary.week, { first: 1, retries: 1, seconds: 10, days: 1 });
  assert.equal(summary.days.size, 2);
  assert.ok(summary.completed);
  assert.equal(summary.latest.segment_id, 0);
  for (const mismatch of [{ first_attempt_id: 'other' }, { version_id: 3 }, { article_id: 5 }]) {
    assert.equal(learningSummary([entry, { ...retry, ...mismatch }], now).completed, false);
  }
});

test('empty and archived activities never lead to a deleted recording task', () => {
  const now = new Date(2026, 11, 13, 20);
  const row = { attempt_id: 'old', created_at: now.toISOString(), deleted: true };
  assert.equal(learningSummary([], now).read, false);
  const data = learningSummary([row], now);
  assert.equal(data.latest, undefined);
  assert.equal(data.first, undefined);
  assert.equal(data.week.days, 1);
  assert.equal(parseRoute('#home').page, 'home');
  assert.equal(parseRoute('#phonemes').page, 'phonemes');
  assert.equal(parseRoute('#training?article=1&action=record').action, 'record');
});

test('all 39 dictionary targets have distinct examples and explained contrasting phones', () => {
  assert.equal(targets.length, 39);
  for (const phone of targets) {
    const lesson = phoneLesson(phone);
    assert.ok(lesson.tip && lesson.difference && lesson.ipa && lesson.alternate);
    assert.notEqual(lesson.example, lesson.contrast);
    assert.notEqual(lesson.ipa, lesson.alternate);
  }
  assert.equal(phoneLesson('constructor'), null);
  assert.equal(phoneLesson('TH').ipa, 'θ');
  assert.equal(phoneLesson('DH').ipa, 'ð');
  assert.equal(phoneLesson('NG').ipa, 'ŋ');
});

test('daily review respects focus, skipped segments, matched retries and manual mastery', () => {
  const item = segment_id => ({ attempt_id: 'a', segment_id });
  const tasks = [{ ...item(1), skipped: true }];
  const words = [
    { word: 'a', status: 'mastered', examples: [item(0)] },
    { word: 'b', status: 'review', examples: [item(2)] },
    { word: 'c', status: 'focus', examples: [item(1), { ...item(3), change: 'matched' }, item(4)] },
  ];
  assert.equal(nextReview({ words, tasks }).example.segment_id, 4);
  words[2].status = 'mastered';
  assert.equal(nextReview({ words, tasks }).word, 'b');
  words[1].status = 'mastered';
  assert.equal(nextReview({ words, tasks }), null);
});

test('replay selects the recorded occurrence within the active reading range', () => {
  const words = [0, 4, 8].map(start => ({start, end:start + 2, text:'us'}));
  const report = {start_offset:4, end_offset:10};
  const cue = {word:'US', seconds:[1, 1.5]};
  assert.equal(replayTarget(words, report, {...cue, reference_index:1}), words[2]);
  assert.equal(replayTarget(words, report, cue), undefined);
  assert.equal(replayTarget(words, report, {start_offset:0, end_offset:2}), undefined);
  assert.equal(replayTarget(words, report, {start_offset:4, end_offset:6}), words[1]);
  report.word_timings = [{start_offset:8, end_offset:10, start_seconds:1.1, end_seconds:1.4}];
  assert.equal(replayTarget(words, report, cue), words[2]);
});
