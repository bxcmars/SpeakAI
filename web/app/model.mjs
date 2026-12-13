export function parseRoute(hash) {
  const [section, query] = hash.slice(1).split('?');
  const params = new URLSearchParams(query);
  const id = key => {
    const value = params.get(key);
    return value != null && /^\d+$/.test(value) && Number.isSafeInteger(Number(value)) ? Number(value) : null;
  };
  return {
    page: ['home', 'phonemes', 'library', 'records'].includes(section) ? section : 'training',
    ...(section === 'records' ? { view: params.get('view') } : {}),
    ...(section === 'training' && params.has('action') ? { action: params.get('action') } : {}),
    article: params.get('article'),
    attempt: params.get('attempt'),
    segment: id('segment'),
    sentence: id('sentence'),
  };
}

export function routeFor(page, values = {}) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(values)) {
    if (value != null) params.set(key, value);
  }
  return '#' + page + (params.size ? '?' + params : '');
}

export function partitionText(characters, start, end, items = []) {
  const parts = [];
  let cursor = start;
  for (const item of items) {
    if (item.start_offset < cursor || item.end_offset > end || item.end_offset <= item.start_offset) continue;
    if (cursor < item.start_offset) parts.push({ text: characters.slice(cursor, item.start_offset).join('') });
    parts.push({ text: characters.slice(item.start_offset, item.end_offset).join(''), item });
    cursor = item.end_offset;
  }
  if (cursor < end) parts.push({ text: characters.slice(cursor, end).join('') });
  return parts;
}

export function findRetrySegment(segments, range) {
  return segments.find(segment => segment.start <= range.start_offset && range.end_offset <= segment.end);
}

export function countReadingTokens(segments, scope) {
  let count = 0;
  for (const segment of segments) {
    if (segment.kind !== 'word' || (scope && (segment.end <= scope.start || segment.start >= scope.end))) continue;
    for (const match of segment.text.matchAll(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu)) {
      if (scope) {
        const start = segment.start + Array.from(segment.text.slice(0, match.index)).length;
        const end = start + Array.from(match[0]).length;
        if (start < scope.start || end > scope.end) continue;
      }
      count += 1;
    }
  }
  return count;
}

export function readingParts(characters, paragraph, words, segments) {
  const parts = [];
  let position = paragraph.start;
  let segmentIndex = 0;
  for (const part of partitionText(characters, paragraph.start, paragraph.end, words)) {
    const end = position + Array.from(part.text).length;
    if (part.item) {
      parts.push({ ...part, start: position, end });
      position = end;
      continue;
    }
    while (position < end) {
      while (segments[segmentIndex]?.end <= position) segmentIndex += 1;
      const segment = segments[segmentIndex];
      const boundary = segment && (segment.start > position ? segment.start : segment.end);
      const next = boundary == null ? end : Math.min(end, boundary);
      parts.push({ text: characters.slice(position, next).join(''), start: position, end: next });
      position = next;
    }
  }
  return parts;
}

export function localDay(date) {
  return [date.getFullYear(), date.getMonth() + 1, date.getDate()]
    .map(number => String(number).padStart(2, '0')).join('-');
}

export function dailyDurations(records) {
  const totals = new Map();
  for (const record of records) {
    const date = new Date(record.created_at);
    const seconds = record.duration_seconds;
    if (!record.created_at || !Number.isFinite(date.getTime()) || !Number.isFinite(seconds) || seconds < 0) continue;
    const day = localDay(date);
    totals.set(day, (totals.get(day) ?? 0) + seconds);
  }
  return Array.from(totals, ([day, seconds]) => ({ day, seconds })).sort((a, b) => a.day.localeCompare(b.day));
}

export function duration(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  const whole = Math.round(seconds);
  return whole >= 3600
    ? Math.floor(whole / 3600) + ' 小时 ' + Math.floor(whole % 3600 / 60) + ' 分'
    : whole >= 60 ? Math.floor(whole / 60) + ' 分 ' + whole % 60 + ' 秒' : whole + ' 秒';
}

const dateTime = new Intl.DateTimeFormat('zh-CN', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' });
export function formatDate(value) {
  return value && Number.isFinite(Date.parse(value)) ? dateTime.format(new Date(value)) : '时间未记录';
}

export function recentFirst(a, b) {
  return (Date.parse(b.created_at) || 0) - (Date.parse(a.created_at) || 0);
}
