// Practice cues describe the dictionary target, never the learner's actual error.
const cues = {
  TH: ['θ', '舌尖轻触上齿边缘，持续送气，声带不振动。', 'thin / sin'],
  DH: ['ð', '舌尖轻触上齿边缘，送气时保持声带振动。', 'then / den'],
  F: ['f', '上齿轻碰下唇，持续送气，喉部放松。', 'fan / van'],
  V: ['v', '上齿轻碰下唇，送气时感受喉部振动。', 'vine / wine'],
  W: ['w', '双唇收圆后迅速滑向元音，上齿不碰下唇。', 'west / vest'],
  R: ['ɹ', '舌身向后收，舌尖不碰上腭。', 'right / light'],
  L: ['l', '舌尖抵住上齿龈，气流从舌两侧通过。', 'light / right'],
  N: ['n', '舌尖抵上齿龈，气流从鼻腔通过。', 'sin / sing'],
  NG: ['ŋ', '舌后部抬向软腭，保持鼻音。', 'sing / sin'],
  S: ['s', '舌尖靠近上齿龈，气流从窄缝通过，喉部不振动。', 'seal / zeal'],
  Z: ['z', '保持舌尖附近的窄缝，同时振动声带。', 'zip / sip'],
  SH: ['ʃ', '舌前部稍后移，双唇略收圆，持续送气。', 'ship / chip'],
  CH: ['tʃ', '舌前部先阻住气流，再放开形成短促摩擦。', 'chip / ship'],
  JH: ['dʒ', '舌前部先阻气再放开，带出有声的摩擦。', 'jeep / cheap'],
  IY: ['i', '舌前部抬高，嘴角略向两侧展开。', 'sheep / ship'],
  IH: ['ɪ', '舌前部略降，唇角放松。', 'ship / sheep'],
  AE: ['æ', '下颌打开，舌身放低并靠前。', 'bad / bed'],
  EH: ['ɛ', '舌身靠前，嘴张开程度小于 /æ/。', 'bed / bad'],
  UH: ['ʊ', '双唇略圆，舌后部抬起并保持放松。', 'full / fool'],
  UW: ['u', '双唇收圆，舌位抬高，保持稳定。', 'fool / full'],
};

export function practiceCue(phone) {
  if (!Object.hasOwn(cues, phone)) return null;
  const [ipa, tip, pair] = cues[phone];
  return '目标 /' + ipa + '/ · ' + tip + ' 对照练习 ' + pair + '。';
}

export function retrySummary(first, retry) {
  if (!first?.attempt_id || retry?.scope !== 'sentence' || retry.first_attempt_id !== first.attempt_id
      || retry.version_id !== first.version_id || retry.article_id !== first.article_id) return null;
  const rows = retry.comparison ?? [];
  if (!rows.length) return null;
  const count = status => rows.filter(row => row.retry_status === status).length;
  const matched = count('matched');
  const omitted = count('suspected_omission');
  return '首读需核听的 ' + rows.length + ' 处中，重读转写匹配 ' + matched
    + ' 处，仍疑似漏读 ' + omitted + ' 处，待核听 ' + (rows.length - matched - omitted)
    + ' 处。转写匹配不能证明发音正确。';
}

// A missing word has no word timing. Only use its own recorded context.
export function listeningRanges(report, characters) {
  const words = report?.word_timings ?? [];
  const ranges = [...words];
  for (const finding of report?.findings ?? []) {
    const { start_offset: start, end_offset: end } = finding;
    if (!['suspected_omission', 'suspected_substitution', 'alignment_review'].includes(finding.kind)
        || !finding.audio_url || !Number.isInteger(start) || !Number.isInteger(end)
        || start < 0 || end <= start || end > characters.length
        || characters.slice(start, end).join('') !== finding.expected
        || ranges.some(row => row.start_offset < end && start < row.end_offset)) continue;
    ranges.push({ start_offset: start, end_offset: end, finding });
  }
  return ranges.sort((a, b) => a.start_offset - b.start_offset);
}
