const timeRange = pair => pair.map(t => t.toFixed(2)).join('–') + ' 秒';

export function overlap(finding, seconds) {
  const context = finding.context;
  return context && context.start_seconds < seconds[1] && seconds[0] < context.end_seconds;
}

export function matches(finding, event) {
  const kind = finding.kind === 'alignment_review' ? 'omission' : finding.kind.replace('suspected_', '');
  if (kind !== event.kind || !overlap(finding, event.seconds)) return false;
  if (kind === 'repetition' || kind === 'addition') {
    const heard = event.heard.toLowerCase().split(/\s+/);
    return Boolean(finding.spoken) && (' ' + heard.join(' ') + ' ').includes(' ' + finding.spoken.toLowerCase() + ' ');
  }
  return event.start <= finding.start_offset && finding.end_offset <= event.end &&
    (kind !== 'substitution' || event.heard.toLowerCase() === finding.spoken?.toLowerCase());
}

export function reviewNote(finding, event, anchors) {
  if (event?.phone === 'conflicting_phones') return '音素复核找到了部分对应发音，可能存在弱读或识别偏差。请回听后再判断。';
  if (event?.phone === 'phones_sparse') return '转写提示疑似跳读，音素复核也很少找到对应发音。请连同前后句回听。';
  if (event) return 'R003 的转写对齐也提示此处异常，尚无独立音素结论。请回听核对。';
  if (['suspected_omission','suspected_substitution','alignment_review'].includes(finding.kind)) {
    const anchor = anchors.find(([a,b,t]) => a === finding.start_offset && b === finding.end_offset && overlap(finding,t));
    if (anchor) return 'R003 在 ' + timeRange(anchor[2]) + ' 定位到了对应声学片段。两项结果有出入，请核对原声。';
  }
  return '仅有原转写提示，R003 证据不足，请回听核对。';
}
