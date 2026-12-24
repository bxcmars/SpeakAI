// Dictionary targets are broad US English examples, not a diagnosis of the speaker.
const cues = {
  AA: ["ɑ", "张开下颌，舌身低而靠后，双唇放松。", "hot", "hut", "AH"],
  AE: ["æ", "嘴角微展，下颌打开，舌身放低并靠前。", "bad", "bed", "EH"],
  AH: ["ʌ", "重读时舌身居中，嘴唇放松。非重读时常弱化为 /ə/，如 about 的首音。", "hut", "hot", "AA"],
  AO: ["ɔ", "舌身稍向后抬，双唇略圆。部分美音口音与 /ɑ/ 合流。", "caught", "cot", "AA"],
  AW: ["aʊ", "先张口，再将舌身向后上方滑动，收圆双唇。", "now", "no", "OW"],
  AY: ["aɪ", "从低舌位起音，向前上方滑动，嘴形渐窄。", "ride", "red", "EH"],
  EH: ["ɛ", "舌身靠前，嘴张开程度小于 /æ/。", "bed", "bad", "AE"],
  ER: ["ɝ", "舌身后收，两侧贴近上臼齿，舌尖不碰上腭。弱读常为 /ɚ/，如 teacher 的末音。", "bird", "bed", "EH"],
  EY: ["eɪ", "舌前部从中高位向上滑，双唇微展。", "late", "let", "EH"],
  IH: ["ɪ", "舌前部略降，唇角放松。", "ship", "sheep", "IY"],
  IY: ["i", "舌前部抬高，嘴角略向两侧展开。", "sheep", "ship", "IH"],
  OW: ["oʊ", "从中后舌位起音，收圆双唇，舌身略向上滑。", "no", "now", "AW"],
  OY: ["ɔɪ", "圆唇起音，再把舌身向前上方滑动，嘴角展开。", "boy", "buy", "AY"],
  UH: ["ʊ", "双唇略圆，舌后部抬起并保持放松。", "full", "fool", "UW"],
  UW: ["u", "双唇收圆，舌位抬高，保持稳定。", "fool", "full", "UH"],
  B: ["b", "双唇闭合蓄气，再轻快放开。词首送气比 /p/ 弱。", "bat", "pat", "P"],
  CH: ["tʃ", "舌前部先阻住气流，再放开形成短促摩擦。", "chip", "ship", "SH"],
  D: ["d", "舌尖抵上齿龈，迅速释放气流，词首送气较弱。", "den", "ten", "T"],
  DH: ["ð", "舌尖轻触上齿边缘，送气时保持声带振动。", "then", "den", "D"],
  F: ["f", "上齿轻碰下唇，持续送气，声带不振动。", "fan", "van", "V"],
  G: ["ɡ", "舌后部抵住软腭再放开，词首送气比 /k/ 弱。", "goat", "coat", "K"],
  HH: ["h", "张开声门轻轻呼气，嘴形提前准备好下一个元音。", "heat", "seat", "S"],
  JH: ["dʒ", "舌前部先阻气再放开，带出有声的摩擦。", "jeep", "cheap", "CH"],
  K: ["k", "舌后部抵住软腭再放开，重读音节开头常有明显送气。", "coat", "goat", "G"],
  L: ["l", "舌尖抵住上齿龈，气流从舌两侧通过。", "light", "right", "R"],
  M: ["m", "双唇闭合，声带振动，气流从鼻腔通过。", "sum", "sun", "N"],
  N: ["n", "舌尖抵上齿龈，气流从鼻腔通过。", "sin", "sing", "NG"],
  NG: ["ŋ", "舌后部抬向软腭，保持鼻音。sing 词尾不另加 /ɡ/。", "sing", "sin", "N"],
  P: ["p", "双唇闭合后迅速放开，重读音节开头常有明显送气。", "pat", "bat", "B"],
  R: ["ɹ", "舌身向后收，舌尖不碰上腭。", "right", "light", "L"],
  S: ["s", "舌尖靠近上齿龈，气流从窄缝通过，声带不振动。", "sip", "zip", "Z"],
  SH: ["ʃ", "舌前部稍后移，双唇略收圆，持续送气。", "ship", "chip", "CH"],
  T: ["t", "舌尖抵上齿龈再迅速放开，重读音节开头常有明显送气。", "ten", "den", "D"],
  TH: ["θ", "舌尖轻触上齿边缘，持续送气，声带不振动。", "thin", "sin", "S"],
  V: ["v", "上齿轻碰下唇，送气时感受喉部振动。", "vine", "wine", "W"],
  W: ["w", "双唇收圆后迅速滑向元音，上齿不碰下唇。", "west", "vest", "V"],
  Y: ["j", "舌前部靠近硬腭，快速滑向下一个元音。", "yet", "jet", "JH"],
  Z: ["z", "保持舌尖附近的窄缝，同时振动声带。", "zip", "sip", "S"],
  ZH: ["ʒ", "舌前部稍后移，略收圆双唇，保持有声摩擦。", "pleasure", "pressure", "SH"],
};

export const targets = Object.keys(cues);
export function phoneLesson(phone) {
  if (!Object.hasOwn(cues, phone)) return null;
  const [ipa, tip, example, contrast, other] = cues[phone];
  return { ipa, tip, example, contrast, alternate: cues[other][0], difference: cues[other][1] };
}

export function practiceCue(phone) {
  const data = phoneLesson(phone);
  if (!data) return null;
  return '目标 /' + data.ipa + '/ · ' + data.tip + ' 对照练习 ' + data.example + ' / ' + data.contrast + '。';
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

// HuBERT offsets are absolute. R003 indices start at the recorded selection.
export function replayTarget(words, report, cue) {
  const normalize = word => word.replaceAll('’', "'").toLowerCase();
  const scoped = words.filter(w => w.start >= (report.start_offset ?? 0) && w.end <= (report.end_offset ?? Infinity));
  const matches = w => normalize(w.text) === normalize(cue.word);
  if (Number.isInteger(cue.start_offset)) {
    return scoped.find(w => w.start === cue.start_offset && w.end === cue.end_offset);
  }
  if (!cue.word || !Array.isArray(cue.seconds)) return;
  const candidates = scoped.filter(matches);
  if (candidates.length === 1) return candidates[0];
  // Cached cues may predate reference_index. Never default to the first occurrence.
  const [start, end] = cue.seconds;
  const timed = candidates.filter(w => report.word_timings?.some(t =>
    t.start_offset === w.start && t.end_offset === w.end && t.start_seconds < end && start < t.end_seconds));
  if (timed.length === 1) return timed[0];
  const indexed = scoped[cue.reference_index];
  if (indexed && (timed.length ? timed : candidates).includes(indexed)) return indexed;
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
