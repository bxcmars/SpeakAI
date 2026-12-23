import { showPhonemes } from './coach.mjs';
import { showHome } from './home.mjs';
import { editArticle } from './editor.mjs';
import { showLibrary } from './library.mjs';
import { parseRoute, routeFor } from './model.mjs';
import { showRecords } from './records.mjs';
import { showTraining } from './training.mjs';
import { askConfirmation, el, showError } from './ui.mjs';

const content = document.getElementById('content');
const primary = document.getElementById('primary-nav');
const menu = document.getElementById('menu-toggle');
let activeHash = location.hash || '#home';
let leaveTraining = null;
let entryIndex = history.state?.speakaiEntry ?? 0;
let restoring = false;
history.replaceState({ speakaiEntry: entryIndex }, '', location.href);

document.querySelector('.skip').addEventListener('click', event => {
  event.preventDefault();
  content.focus();
  content.scrollIntoView();
});

function setMenu(open) {
  menu.setAttribute('aria-expanded', String(open));
  primary.classList.toggle('open', open);
}
document.addEventListener('pointerdown', event => {
  if (primary.classList.contains('open') && !primary.contains(event.target) && !menu.contains(event.target)) setMenu(false);
});
primary.addEventListener('click', event => {
  if (event.target.closest('a')) setMenu(false);
});
menu.addEventListener('click', () => setMenu(menu.getAttribute('aria-expanded') !== 'true'));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
    setMenu(false);
    menu.focus();
  }
});

function openEditor(article, page, sample) {
  if (leaveTraining?.busy() || leaveTraining?.dirty()) return;
  editArticle({ article, sample, onSaved: version => {
    if (page === 'library') render();
    else navigate(routeFor('training', { article: version.article_id }));
  } });
}

async function render(focus = false) {
  leaveTraining?.close();
  leaveTraining = null;
  for (const audio of content.querySelectorAll('audio')) audio.pause();
  const route = parseRoute(activeHash);
  for (const link of primary.querySelectorAll('a')) {
    if (link.hash === '#' + route.page) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  document.title = { home: '学习首页', phonemes: '音素示范', library: '文章库', records: '学习记录', training: '朗读训练' }[route.page] + ' · SpeakAI';
  const root = el('div', 'page page-' + route.page);
  content.replaceChildren(root);
  if (focus) content.focus();
  const options = {
    route, openEditor, navigate, reload: render,
    track: guard => { if (root.isConnected) leaveTraining = guard; },
    replaceRoute(hash) {
      if (!root.isConnected) return;
      activeHash = hash;
      history.replaceState({ speakaiEntry: entryIndex }, '', hash);
    },
  };
  const page = { home: showHome, phonemes: showPhonemes, library: showLibrary, records: showRecords, training: showTraining }[route.page];
  try { await page(root, options); }
  catch (error) { if (root.isConnected) showError(root, error, render); }
}

function restoreEntry() {
  const destination = history.state?.speakaiEntry;
  const distance = Number.isInteger(destination) ? entryIndex - destination : -1;
  if (distance) {
    restoring = true;
    history.go(distance);
  }
}

let decidingLeave = false;
async function navigate(hash, fromHistory = false) {
  if (decidingLeave) return;
  if (restoring) return;
  if (fromHistory) document.querySelector('.app-confirm .secondary')?.click();
  if (activeHash === hash) {
    if (fromHistory && Number.isInteger(history.state?.speakaiEntry)) entryIndex = history.state.speakaiEntry;
    return;
  }
  if (leaveTraining?.busy()) {
    if (fromHistory) restoreEntry();
    return;
  }
  if (leaveTraining?.dirty()) {
    decidingLeave = true;
    const leave = await askConfirmation('离开朗读训练？', '丢弃并离开', '这段录音尚未提交，离开后将丢失。');
    decidingLeave = false;
    if (!leave) {
      if ((location.hash || '#home') !== activeHash) restoreEntry();
      return;
    }
    if (fromHistory) hash = location.hash || '#home';
  }
  activeHash = hash;
  if (!fromHistory) history.pushState({ speakaiEntry: ++entryIndex }, '', hash);
  else if (Number.isInteger(history.state?.speakaiEntry)) entryIndex = history.state.speakaiEntry;
  else history.replaceState({ speakaiEntry: ++entryIndex }, '', hash);
  setMenu(false);
  window.scrollTo(0, 0);
  render(true);
}

document.addEventListener('click', event => {
  const anchor = event.target.closest('a[href^="#"]');
  if (!anchor || anchor.classList.contains('skip') || event.defaultPrevented ||
      event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  navigate(anchor.hash);
});
function syncLocation() {
  const hash = location.hash || '#home';
  if (restoring && history.state?.speakaiEntry === entryIndex && hash === activeHash) restoring = false;
  navigate(hash, true);
}
window.addEventListener('popstate', syncLocation);
window.addEventListener('hashchange', syncLocation);
render();
