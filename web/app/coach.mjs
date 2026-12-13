import { phoneLesson, targets } from './practice.mjs';
import { button, el, select } from './ui.mjs';
import { markMisrecognition } from './api.mjs';

function lesson(lessonData, voice, play) {
  const box = el('div', 'phone-lesson');
  for (const [ipa, text, tip] of [
    [lessonData.ipa, lessonData.example, lessonData.tip],
    [lessonData.alternate, lessonData.contrast, lessonData.difference],
  ]) {
    const row = el('div', 'phone-example');
    const hear = button('/' + ipa + '/ · ' + text, 'volume', 'button secondary slim');
    hear.onclick = () => play('/api/phone-examples/' + text + '/demo?voice=' + voice.value,
      '慢速例词 · ' + text, undefined, box, [], 0.75);
    row.append(hear, el('p', '', tip));
    box.append(row);
  }
  return box;
}

export function phoneGuide(voice, play) {
  const guide = el('details', 'panel phone-guide');
  const picker = select('选择目标音素', targets.map(key => {
    const { ipa, example } = phoneLesson(key);
    return [key, '/' + ipa + '/ · ' + example];
  }));
  const body = el('div');
  picker.onchange = () => {
    body.querySelector('audio')?.pause();
    body.replaceChildren(lesson(phoneLesson(picker.value), voice, play));
  };
  picker.value = 'TH';
  picker.onchange();
  guide.append(el('summary', '', '音素跟练 · ' + targets.length + ' 个常用音素'),
    el('p', 'muted', '按常见美音标注。选择目标音素，点例词听慢速示范，再对照两种发音动作。'), picker, body);
  return guide;
}

export function addLesson(host, phone, word, voice, play, demo, original) {
  const data = phoneLesson(phone);
  if (data) host.append(lesson(data, voice, play));
  if (!demo) return;
  const compare = button('慢速示范 → 原声', 'play', 'button secondary slim slow-compare');
  compare.onclick = () => play(demo(), '1 / 2 · 0.75 倍示范 · ' + word, undefined, host,
    [{ url: original, label: '2 / 2 · 原声音素片段 · ' + word }], 0.75);
  host.append(compare);
}

export function reviewControl(row, report, item, changed) {
  if (!Number.isInteger(item.id)) return;
  const toggle = button('', null, 'button quiet slim dispute');
  const note = el('p', 'muted');
  note.setAttribute('role', 'status');
  function update() {
    const disputed = Boolean(item.user_disputed);
    toggle.textContent = disputed ? '撤销误识别标记' : '标记为误识别';
    toggle.setAttribute('aria-pressed', String(disputed));
    note.textContent = disputed ? '你已标记为误识别。此提示不参与练习推荐，原始评测保留。' : '';
    note.hidden = !disputed;
  }
  toggle.onclick = async () => {
    toggle.disabled = true;
    try {
      const saved = await markMisrecognition(report.attempt_id, item.id, !item.user_disputed);
      item.user_disputed = saved.selected;
      update();
      changed();
    } catch {
      note.hidden = false;
      note.textContent = '标记未保存，请重试。';
    } finally { toggle.disabled = false; }
  };
  update();
  row.append(toggle, note);
}
