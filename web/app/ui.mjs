export function el(name, className, content) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (content != null) node.textContent = content;
  return node;
}

export function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', './icons.svg#' + name);
  svg.append(use);
  return svg;
}

export function button(label, glyph, className = 'button secondary') {
  const control = el('button', className);
  control.type = 'button';
  if (glyph) control.append(icon(glyph));
  if (label) control.append(el('span', '', label));
  return control;
}

export function iconButton(label, glyph, className = 'icon-button') {
  const control = button('', glyph, className);
  control.setAttribute('aria-label', label);
  control.title = label;
  return control;
}

export function link(label, target, glyph, className = 'button secondary') {
  const control = el('a', className);
  control.href = target;
  if (glyph) control.append(icon(glyph));
  control.append(el('span', '', label));
  return control;
}

export function heading(title, description) {
  const header = el('div', 'page-title');
  header.append(el('h1', '', title));
  if (description) header.append(el('p', '', description));
  return header;
}

export function statusBox(title, description, glyph = 'file', action = null) {
  const box = el('div', 'empty');
  box.append(icon(glyph), el('h3', '', title));
  if (description) box.append(el('p', '', description));
  if (action) box.append(action);
  return box;
}

export function showError(parent, error, retry) {
  const action = retry ? button('重试', 'reset') : null;
  if (action) action.addEventListener('click', retry);
  const box = statusBox('暂时无法加载', error instanceof TypeError ? '请确认本机服务已启动。' : error.message, 'reset', action);
  box.setAttribute('role', 'alert');
  parent.replaceChildren(box);
}

export function panel(title, glyph) {
  const root = el('section', 'panel');
  const header = el('h2', 'panel-title');
  if (glyph) header.append(icon(glyph));
  header.append(document.createTextNode(title));
  root.append(header);
  return root;
}

export function stat(label, value, glyph, tone = '') {
  const card = el('div', 'panel stat');
  const pictogram = el('span', 'stat-icon ' + tone);
  pictogram.append(icon(glyph));
  const text = el('div');
  text.append(el('div', 'stat-label', label), el('strong', 'stat-value', value));
  card.append(pictogram, text);
  return card;
}

export function select(label, values) {
  const node = el('select');
  node.setAttribute('aria-label', label);
  for (const [value, text] of values) {
    const option = el('option', '', text);
    option.value = value;
    node.append(option);
  }
  return node;
}

export function openModal(dialog) {
  // Keep the page at its original width while the backdrop covers the gutter.
  const root = document.documentElement;
  if (!document.querySelector('dialog[open]')) {
    const gutter = Math.max(0, window.innerWidth - root.getBoundingClientRect().width);
    root.style.setProperty('--modal-gutter', gutter + 'px');
  }
  dialog.showModal();
}

export function askConfirmation(title, action, message) {
  if (document.querySelector('.app-confirm')) return Promise.resolve(false);
  const dialog = el('dialog', 'app-confirm');
  dialog.setAttribute('aria-labelledby', 'confirm-title');
  dialog.setAttribute('aria-describedby', 'confirm-message');
  const heading = el('h2', '', title);
  heading.id = 'confirm-title';
  const description = el('p', '', message);
  description.id = 'confirm-message';
  const close = iconButton('关闭', 'close');
  const cancel = button('取消', null, 'button secondary');
  const accept = button(action, null, 'button confirm-action');
  cancel.autofocus = true;
  const header = el('div', 'confirm-header');
  header.append(heading, close);
  const actions = el('div', 'dialog-actions');
  actions.append(cancel, accept);
  dialog.append(header, description, actions);
  document.body.append(dialog);
  return new Promise(resolve => {
    const finish = decision => {
      dialog.close();
      dialog.remove();
      resolve(decision);
    };
    close.onclick = cancel.onclick = () => finish(false);
    accept.onclick = () => finish(true);
    dialog.oncancel = event => { event.preventDefault(); finish(false); };
    dialog.onclick = event => {
      if (event.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (event.clientX < r.left || event.clientX > r.right ||
          event.clientY < r.top || event.clientY > r.bottom) finish(false);
    };
    openModal(dialog);
  });
}
