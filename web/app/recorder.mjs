import { startRecording } from '/recording-check/recording.mjs';
import { submitRecording } from './api.mjs';
import { askConfirmation, button, el, icon } from './ui.mjs';

export function clockText(seconds) {
  const whole = Math.max(0, Math.floor(Number.isFinite(seconds) ? seconds : 0));
  return [Math.floor(whole / 60), whole % 60].map(value => String(value).padStart(2, '0')).join(':');
}

function microphoneError(error) {
  if (error.name === 'NotAllowedError') return '麦克风权限未开启，请在浏览器地址栏允许后重试。';
  if (error.name === 'NotFoundError') return '未找到麦克风。请连接麦克风并检查 Windows 的声音输入设置。';
  if (error.name === 'NotReadableError') return '麦克风正在使用或不可读。请检查 Windows 的声音输入设置。';
  return error.message;
}

export function makeRecorder({ target, blockMessage, onChange, stopPlayback, onSaved }) {
  const panel = el('section', 'panel recorder');
  const title = el('h2', 'panel-title');
  title.append(icon('mic'), document.createTextNode('我的录音'));
  const state = el('p', 'recorder-message');
  state.setAttribute('role', 'status');
  const hint = el('p', 'recorder-message');
  const time = el('output', 'record-time', '00:00');
  time.setAttribute('aria-label', '录音时间');
  const controls = el('div', 'record-controls');
  const pause = button('暂停', 'pause', 'button quiet');
  const main = button('开始录音', 'mic', 'button record-main');
  const reset = button('重录', 'reset', 'button quiet');
  const discard = button('删除', 'close', 'button discard-draft');
  discard.setAttribute('aria-label', '删除未提交的录音');
  controls.append(pause, main, reset, discard);

  const preview = el('audio', 'audio');
  preview.controls = true;
  preview.preload = 'metadata';
  preview.setAttribute('aria-label', '提交前试听录音');
  const draftControls = el('div', 'draft-controls');
  const upload = button('提交评测', 'check', 'button primary');
  draftControls.append(el('p', 'muted', '请先提交录音，刷新或关闭页面会丢失未提交的录音。'), preview, upload);
  const meter = el('meter', 'mic-level');
  meter.setAttribute('aria-label', '麦克风输入音量');
  meter.max = 100;
  meter.hidden = true;
  panel.append(title, time, meter, controls, state, hint, draftControls);

  let context, analyser, samples;
  function startMeter(stream) {
    try {
      context = new AudioContext();
      analyser = context.createAnalyser();
      analyser.fftSize = 2048;
      samples = new Float32Array(analyser.fftSize);
      context.createMediaStreamSource(stream).connect(analyser);
      meter.hidden = false;
      const current = context;
      current.resume().catch(() => { if (context === current) stopMeter(); });
    } catch { stopMeter(); }
  }
  function stopMeter() {
    meter.hidden = true;
    meter.value = 0;
    analyser = samples = null;
    context?.close().catch(() => {});
    context = null;
  }

  let capture;
  let draft;
  let draftUrl;
  let pending = '';
  let closed = false;
  let elapsed = 0;
  let resumedAt = null;
  let interval;
  let recordingTarget;

  let meterFrame;
  let lastFrame;
  function drawLevel(now) {
    if (!analyser || resumedAt === null) return;
    analyser.getFloatTimeDomainData(samples);
    let power = 0;
    for (const sample of samples) power += sample * sample;
    const db = 10 * Math.log10(power / samples.length || 1e-10);
    const target = Math.max(0, Math.min(100, (db + 60) * 100 / 60));
    // Smooth the display only. Follow speech onset faster than brief dips between syllables.
    const tau = target > meter.value ? 110 : 320;
    const dt = Math.max(0, Math.min(now - lastFrame, 80));
    lastFrame = now;
    const level = target + (meter.value - target) * Math.exp(-dt / tau);
    meter.value = level < 0.5 ? 0 : level;
    meterFrame = requestAnimationFrame(drawLevel);
  }

  function updateTimer() {
    time.value = clockText(elapsed + (resumedAt == null ? 0 : (performance.now() - resumedAt) / 1000));
  }

  function freezeTimer() {
    if (resumedAt != null) elapsed += (performance.now() - resumedAt) / 1000;
    resumedAt = null;
    clearInterval(interval);
    cancelAnimationFrame(meterFrame);
    meter.value = 0;
    updateTimer();
  }

  function beginTimer() {
    resumedAt = performance.now();
    interval = setInterval(updateTimer, 200);
    lastFrame = resumedAt;
    meterFrame = requestAnimationFrame(drawLevel);
  }

  function clearDraft() {
    preview.pause();
    preview.removeAttribute('src');
    if (draftUrl) URL.revokeObjectURL(draftUrl);
    draftUrl = null;
    draft = null;
  }

  function setMain(label, glyph) {
    if (main.getAttribute('aria-label') === label) return;
    main.replaceChildren(icon(glyph), el('span', '', label));
    main.setAttribute('aria-label', label);
  }

  function update() {
    const reason = blockMessage();
    panel.classList.toggle('capturing', Boolean(capture));
    draftControls.hidden = !draft;
    main.hidden = Boolean(draft);
    pause.hidden = !capture;
    reset.hidden = discard.hidden = !draft;
    pause.textContent = capture?.state === 'paused' ? '继续' : '暂停';
    setMain(capture ? '结束录音' : '开始录音', capture ? 'stop' : 'mic');
    main.disabled = Boolean(pending || (!capture && reason) || capture?.state === 'inactive');
    pause.disabled = main.disabled;
    reset.disabled = discard.disabled = Boolean(pending);
    upload.disabled = Boolean(pending);
    state.hidden = Boolean(reason) && !capture && !draft;
    hint.hidden = Boolean(capture || draft);
    hint.textContent = reason || '单次录音最长约 2 分钟。';
    onChange();
  }

  async function begin() {
    if (pending || capture || draft || blockMessage()) return;
    recordingTarget = target();
    stopPlayback();
    pending = 'permission';
    elapsed = 0;
    updateTimer();
    state.textContent = '正在连接麦克风…';
    update();
    try {
      const session = await startRecording();
      if (closed) {
        session.stop().catch(() => {});
        session.close();
        return;
      }
      capture = session;
      startMeter(session.stream);
      session.finished.then(stopMeter, stopMeter);
      state.textContent = '正在录音';
      beginTimer();
      session.finished.then(file => {
        if (closed) return;
        freezeTimer();
        capture = null;
        draft = file;
        draftUrl = URL.createObjectURL(file);
        preview.src = draftUrl;
        state.textContent = '录音已结束，试听后提交。';
        update();
        upload.focus();
      }, error => {
        if (closed) return;
        freezeTimer();
        capture = null;
        state.textContent = microphoneError(error);
        update();
      });
    } catch (error) {
      if (!closed) state.textContent = microphoneError(error);
    } finally {
      pending = '';
      if (!closed) update();
    }
  }

  main.addEventListener('click', () => {
    if (!capture) { begin(); return; }
    if (capture.state === 'inactive') return;
    state.textContent = '正在结束录音…';
    capture.stop().catch(() => {});
    update();
  });
  pause.addEventListener('click', () => {
    if (capture?.state === 'paused') {
      capture.resume();
      beginTimer();
      state.textContent = '正在录音';
    } else if (capture?.state === 'recording') {
      capture.pause();
      freezeTimer();
      state.textContent = '录音已暂停';
    }
    update();
  });
  reset.addEventListener('click', async () => {
    if (!await askConfirmation('重新录音？', '重新录音', '重新录音会丢弃当前未提交的录音。')) return;
    clearDraft();
    begin();
  });
  discard.addEventListener('click', async () => {
    if (!draft || pending || !await askConfirmation('删除录音？', '删除录音', '这段未提交的录音将无法恢复。已保存的记录不受影响。')) return;
    clearDraft();
    recordingTarget = null;
    elapsed = 0;
    updateTimer();
    state.textContent = '已删除本次录音。';
    update();
    main.focus();
  });
  preview.addEventListener('play', () => stopPlayback(preview));
  upload.addEventListener('click', async () => {
    if (!draft || pending) return;
    preview.pause();
    pending = 'upload';
    const stages = { prepare: '正在处理录音格式…', recognize: '正在识别语音…', analyze: '正在对齐原文、分析停顿…', save: '正在保存练习记录…' };
    state.textContent = '正在提交录音至本机…';
    panel.setAttribute('aria-busy', 'true');
    update();
    try {
      const report = await submitRecording(draft, recordingTarget, stage => {
        if (!closed && Object.hasOwn(stages, stage) && state.textContent !== stages[stage]) state.textContent = stages[stage];
      });
      if (closed) return;
      clearDraft();
      state.textContent = '本次朗读已保存。';
      onSaved(report);
    } catch (error) {
      if (!closed) state.textContent = '提交失败。' + (error instanceof TypeError ? '请确认本机服务已启动后重试。' : error.message);
    } finally {
      panel.removeAttribute('aria-busy');
      pending = '';
      if (!closed) update();
    }
  });

  update();
  return {
    panel, refresh: update, focus: () => main.focus(), dirty: () => Boolean(capture || draft), busy: () => Boolean(pending),
    capturing: () => Boolean(capture || pending === 'permission'),
    close() {
      closed = true;
      stopMeter();
      freezeTimer();
      if (capture) {
        capture.stop().catch(() => {});
        capture.close();
      }
      clearDraft();
    },
  };
}
