import { previewImport, saveArticle } from './api.mjs';
import { button, el, iconButton, openModal } from './ui.mjs';

const dialog = document.getElementById('editor');

export function editArticle({ article, sample, onSaved }) {
  if (dialog.open) return;
  const header = el('div', 'dialog-heading');
  const close = iconButton('关闭文章编辑', 'close');
  const title = el('h2', '', article ? '编辑文章' : '导入文章');
  title.id = 'editor-title';
  header.append(title, close);

  const form = el('form', 'editor-form');
  const name = el('input');
  form.noValidate = true;
  name.required = true;
  name.maxLength = 200;
  name.value = article?.title ?? sample?.title ?? '';
  const body = el('textarea');
  body.required = true;
  body.maxLength = 200000;
  body.rows = 9;
  body.value = article?.body ?? sample?.body ?? '';
  body.lang = 'en';
  const nameLabel = el('label', 'field', '文章标题');
  nameLabel.append(name);
  const bodyLabel = el('label', 'field', '英文正文');
  bodyLabel.append(body);
  const message = el('p', 'form-message');
  message.setAttribute('role', 'status');
  const cancel = button('取消', null, 'button secondary');
  const save = button(article ? '保存新版' : '保存文章', 'check', 'button primary');
  save.type = 'submit';
  const actions = el('div', 'dialog-actions');
  actions.append(cancel, save);

  const file = el('input');
  file.type = 'file';
  file.accept = '.txt,.docx,.pdf';
  const extract = button('提取正文', 'file');
  const upload = el('div', 'upload');
  const fileLabel = el('label', 'field', '选择文件（TXT、DOCX 或文本型 PDF）');
  fileLabel.append(file);
  upload.append(fileLabel, extract);
  form.append(upload, nameLabel, bodyLabel, message, actions);
  dialog.replaceChildren(header, form);

  let busy = false;
  function setBusy(next) {
    busy = next;
    for (const item of [file, extract, close, cancel, save, name, body]) item.disabled = busy;
  }

  extract.addEventListener('click', async () => {
    if (!file.files[0]) {
      message.textContent = '请先选择一个文件。';
      file.focus();
      return;
    }
    setBusy(true);
    message.textContent = '正在提取正文…';
    try {
      const preview = await previewImport(file.files[0]);
      name.value = preview.filename.replace(/\.[^.]+$/, '').slice(0, name.maxLength);
      body.value = preview.text;
      message.textContent = preview.skipped_pages?.length
        ? '第 ' + preview.skipped_pages.join('、') + ' 页未提取到文字，请核对正文。'
        : '正文已提取，校对后保存。';
    } catch (error) {
      message.textContent = '提取失败。' + error.message;
    } finally {
      setBusy(false);
    }
  });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (busy) return;
    if (!name.value.trim() || !body.value.trim()) {
      message.textContent = '请输入文章标题和正文。';
      (name.value.trim() ? body : name).focus();
      return;
    }
    setBusy(true);
    message.textContent = '正在保存…';
    try {
      const version = await saveArticle(article?.article_id, name.value, body.value);
      dialog.close();
      onSaved(version);
    } catch (error) {
      message.textContent = '保存失败。' + error.message;
    } finally {
      setBusy(false);
    }
  });

  function discard(event) {
    event.preventDefault();
    if (!busy) dialog.close();
  }
  dialog.oncancel = discard;
  close.addEventListener('click', discard);
  cancel.addEventListener('click', discard);
  openModal(dialog);
  name.focus();
}
