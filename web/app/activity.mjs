import { localDay, recentFirst } from './model.mjs';

export function nextReview({ words, tasks }) {
  const skipped = new Set(tasks.filter(t => t.skipped).map(t => t.attempt_id + ':' + t.segment_id));
  for (const status of ['focus', 'review']) {
    for (const word of words) {
      if (word.status !== status) continue;
      const example = word.examples.find(e => e.change !== 'matched' &&
        !skipped.has(e.attempt_id + ':' + e.segment_id));
      if (example) return { word: word.word, status, example };
    }
  }
  return null;
}

export function lastDemo() {
  try { return JSON.parse(localStorage.getItem('speakai.reader.position')); }
  catch { return null; }
}

export function learningSummary(rows, now = new Date()) {
  const today = localDay(now);
  const monday = new Date(now);
  monday.setDate(now.getDate() - (now.getDay() + 6) % 7);
  const start = localDay(monday);
  const days = new Map();
  const week = { first: 0, retries: 0, seconds: 0, days: 0 };
  const valid = rows.filter(row => row.created_at && Number.isFinite(Date.parse(row.created_at))
    && Date.parse(row.created_at) <= now.getTime()).sort(recentFirst);
  for (const row of valid) {
    const day = localDay(new Date(row.created_at));
    if (!days.has(day)) days.set(day, []);
    days.get(day).push(row);
    if (day < start) continue;
    if (days.get(day).length === 1) week.days++;
    if (row.first_attempt_id) week.retries++;
    else week.first++;
    if (Number.isFinite(row.duration_seconds) && row.duration_seconds > 0) week.seconds += row.duration_seconds;
  }
  const readings = days.get(today) ?? [];
  const firsts = readings.filter(row => !row.first_attempt_id);
  const completed = firsts.some(first => readings.some(retry => retry.first_attempt_id === first.attempt_id
    && retry.version_id === first.version_id && retry.article_id === first.article_id));
  return { days, today, week, latest: valid.find(row => !row.deleted),
    first: firsts.find(row => !row.deleted), read: firsts.length > 0, completed };
}
