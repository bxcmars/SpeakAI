import { phoneLesson, targets } from './practice.mjs';
import { button, el, heading, panel, select } from './ui.mjs';
import { markMisrecognition } from './api.mjs';

const exampleUrl = (text, voice) => '/api/phone-examples/' + text + '/demo?voice=' + voice.value;

function lesson(lessonData, voice, play) {
  const box = el('div', 'phone-lesson');
  for (const [ipa, text, tip] of [
    [lessonData.ipa, lessonData.example, lessonData.tip],
    [lessonData.alternate, lessonData.contrast, lessonData.difference],
  ]) {
    const row = el('div', 'phone-example');
    const hear = button('/' + ipa + '/ · ' + text, 'volume', 'button secondary slim');
    hear.onclick = () => play(exampleUrl(text, voice),
      '慢速例词 · ' + text, undefined, box, [], 0.75);
    row.append(hear, el('p', '', tip));
    box.append(row);
  }
  return box;
}

const vowels = new Set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split(' '));

export function showPhonemes(root) {
  const page = el('div', 'home-page phone-guide');
  const header = el('div', 'workspace-heading');
  const controls = el('div', 'phone-controls');
  const voice = select('示范口音', [['american', '美式英语'], ['british', '英式英语']]);
  const speed = select('示范速度', [['0.75', '慢速 0.75×'], ['1', '原速 1×']]);
  controls.append(voice, speed);
  header.append(heading('音素示范', '选择音素，听例词，比较两种发音动作。音标按常见美音标注。'), controls);

  const layout = el('div', 'phone-layout');
  const library = el('div', 'phone-groups');
  const compare = panel('发音对照', 'headphones');
  compare.classList.add('phone-comparison');
  const pair = el('div');
  const audio = el('audio', 'audio');
  audio.controls = true;
  audio.hidden = true;
  const status = el('p', 'muted');
  status.setAttribute('role', 'status');
  compare.append(pair, status, audio);
  const stop = () => {
    audio.pause();
    audio.removeAttribute('src');
    audio.load();
    audio.hidden = true;
    status.textContent = '';
  };
  speed.onchange = () => { audio.playbackRate = Number(speed.value); };
  voice.onchange = stop;
  async function play(text) {
    audio.defaultPlaybackRate = Number(speed.value);
    audio.src = exampleUrl(text, voice);
    speed.onchange();
    audio.hidden = false;
    audio.setAttribute('aria-label', '例词示范 ' + text);
    status.textContent = '正在加载示范 · ' + text;
    try {
      await audio.play();
      status.textContent = '例词示范 · ' + text;
    } catch (error) {
      if (error.name !== 'AbortError') status.textContent = '无法播放示范，请检查本机语音资源后重试。';
    }
  }

  let selected;
  function choose(key, tile) {
    stop();
    selected?.setAttribute('aria-pressed', 'false');
    selected = tile;
    tile.setAttribute('aria-pressed', 'true');
    const data = phoneLesson(key);
    pair.replaceChildren();
    for (const [label, ipa, text, tip] of [
      ['目标音', data.ipa, data.example, data.tip],
      ['易混音', data.alternate, data.contrast, data.difference],
    ]) {
      const card = el('div', 'sound-card');
      const line = el('div', 'sound-line');
      const listen = button('听例词', 'volume', 'button secondary slim');
      listen.setAttribute('aria-label', '听例词 ' + text);
      listen.onclick = () => play(text);
      line.append(el('strong', '', '/' + ipa + '/'), el('span', '', text), listen);
      card.append(el('span', 'sound-label', label), line, el('p', '', tip));
      pair.append(card);
    }
  }

  for (const [name, isVowel] of [['元音', true], ['辅音', false]]) {
    const keys = targets.filter(key => vowels.has(key) === isVowel);
    const group = panel(name + ' · ' + keys.length, 'volume');
    const grid = el('div', 'sound-grid');
    for (const key of keys) {
      const { ipa, example } = phoneLesson(key);
      const tile = button('', null, 'sound-tile');
      tile.append(el('strong', '', '/' + ipa + '/'), el('span', '', example));
      tile.setAttribute('aria-pressed', 'false');
      tile.onclick = () => {
        choose(key, tile);
        if (matchMedia('(max-width: 850px)').matches) compare.scrollIntoView({ block: 'start' });
      };
      grid.append(tile);
      if (key === 'TH') choose(key, tile);
    }
    group.append(grid);
    library.append(group);
  }
  layout.append(library, compare);
  page.append(header, layout);
  root.replaceChildren(page);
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
