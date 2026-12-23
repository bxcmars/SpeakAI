const formats = [
  'audio/webm;codecs=opus',
  'audio/ogg;codecs=opus',
  'audio/mp4',
];
const extensions = { 'audio/webm': 'webm', 'audio/ogg': 'ogg', 'audio/mp4': 'm4a' };

export async function startRecording({
  mediaDevices = globalThis.navigator?.mediaDevices,
  Recorder = globalThis.MediaRecorder,
} = {}) {
  if (!mediaDevices?.getUserMedia && globalThis.isSecureContext === false) {
    throw new Error('当前连接无法使用麦克风。手机请通过受信任的 HTTPS 地址打开，或在服务所在电脑使用本机入口。');
  }
  if (!mediaDevices?.getUserMedia || !Recorder) {
    throw new Error('浏览器无法访问麦克风。请用 Edge 或 Chrome 打开本机服务地址。');
  }
  const format = formats.find(type => Recorder.isTypeSupported(type));
  if (!format) throw new Error('浏览器不支持本机服务可读取的录音格式。');

  const stream = await mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  let recorder;
  let finished;
  let timer;
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    clearTimeout(timer);
    for (const track of stream.getTracks()) track.stop();
  };
  try {
    recorder = new Recorder(stream, { mimeType: format });
    const chunks = [];
    finished = new Promise((resolve, reject) => {
      recorder.addEventListener('dataavailable', event => {
        if (event.data.size) chunks.push(event.data);
      });
      recorder.addEventListener('error', event => {
        release();
        reject(event.error || new Error('录音中断，请重录。'));
      }, { once: true });
      recorder.addEventListener('stop', () => {
        release();
        const type = recorder.mimeType || format;
        const extension = extensions[type.split(';', 1)[0].toLowerCase()];
        if (!extension || chunks.length === 0) {
          reject(new Error('没有生成可提交的录音，请重录。'));
          return;
        }
        resolve(new File(chunks, `reading.${extension}`, { type }));
      }, { once: true });
    });
    recorder.start(250);
    timer = setTimeout(() => {
      if (recorder.state !== 'inactive') recorder.stop();
    }, 119_000);
  } catch (error) {
    release();
    throw error;
  }

  return {
    stream,
    get state() { return recorder.state; },
    finished,
    pause() { if (recorder.state === 'recording') recorder.pause(); },
    resume() { if (recorder.state === 'paused') recorder.resume(); },
    stop() {
      if (recorder.state !== 'inactive') recorder.stop();
      return finished;
    },
    close: release,
  };
}

export async function uploadRecording(file, target, send = globalThis.fetch) {
  const form = new FormData();
  let path = '/api/attempts';
  if (target.firstAttemptId) {
    path += `/${encodeURIComponent(target.firstAttemptId)}/retries`;
    if (target.retrySegmentId == null) form.set('sentence_id', target.sentenceId);
    else path += `?retry_segment_id=${encodeURIComponent(target.retrySegmentId)}`;
  } else {
    if (target.firstKind) path += '?' + new URLSearchParams({ first_kind: target.firstKind, first_id: target.firstId });
    form.set('article_id', target.articleId);
    form.set('version_id', target.versionId);
  }
  form.set('file', file);
  const response = await send(path, { method: 'POST', body: form });
  if (!response.ok) {
    const result = await response.json().catch(() => null);
    throw new Error(typeof result?.detail === 'string' ? result.detail : `无法提交录音（${response.status}）。`);
  }
  return response.json();
}
