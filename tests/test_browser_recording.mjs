import assert from 'node:assert/strict';
import test from 'node:test';

import { startRecording, uploadRecording } from '../web/recording-check/recording.mjs';

class RecorderFixture extends EventTarget {
  static isTypeSupported(type) {
    return type === 'audio/webm;codecs=opus';
  }

  constructor(_stream, { mimeType }) {
    super();
    this.mimeType = mimeType;
    this.state = 'inactive';
  }

  start() { this.state = 'recording'; }
  pause() { this.state = 'paused'; }
  resume() { this.state = 'recording'; }

  stop() {
    this.state = 'inactive';
    queueMicrotask(() => {
      const data = new Event('dataavailable');
      data.data = new Blob(['recorded'], { type: this.mimeType });
      this.dispatchEvent(data);
      this.dispatchEvent(new Event('stop'));
    });
  }
}

test('recording can pause and resume, then releases the microphone and preserves actual format', async () => {
  let stopped = 0;
  const getUserMedia = async () => ({ getTracks: () => [{ stop: () => { stopped++; } }] });
  const capture = await startRecording({ mediaDevices: { getUserMedia }, Recorder: RecorderFixture });
  assert.equal(capture.state, 'recording');
  capture.pause();
  assert.equal(capture.state, 'paused');
  capture.resume();
  assert.equal(capture.state, 'recording');
  const recording = await capture.stop();
  assert.equal(capture.state, 'inactive');
  assert.equal(stopped, 1);
  assert.equal(recording.type, 'audio/webm;codecs=opus');
  assert.equal(recording.name, 'reading.webm');
  assert.equal(await recording.text(), 'recorded');
});

test('unsupported recording formats are rejected before requesting permission', async () => {
  class Unsupported extends RecorderFixture {
    static isTypeSupported() { return false; }
  }
  let requested = false;
  const getUserMedia = async () => { requested = true; };
  await assert.rejects(startRecording({ mediaDevices: { getUserMedia }, Recorder: Unsupported }), /录音格式/);
  assert.equal(requested, false);
});

test('uploads preserve the filename and use different fields for the first reading and retry', async () => {
  const file = new File(['audio'], 'reading.m4a', { type: 'audio/mp4' });
  const uploads = [];
  const send = async (path, options) => {
    uploads.push([path, options.method, options.body]);
    return new Response(JSON.stringify({ attempt_id: 'result' }), { status: 201 });
  };

  await uploadRecording(file, { articleId: 3, versionId: 9 }, send);
  await uploadRecording(file, { firstAttemptId: 'first', sentenceId: 17 }, send);
  await uploadRecording(file, { firstAttemptId: 'first', retrySegmentId: 0 }, send);
  assert.equal(uploads[0][0], '/api/attempts');
  assert.equal(uploads[0][1], 'POST');
  assert.equal(uploads[0][2].get('article_id'), '3');
  assert.equal(uploads[0][2].get('version_id'), '9');
  assert.equal(uploads[0][2].get('file').name, 'reading.m4a');
  assert.equal(uploads[1][0], '/api/attempts/first/retries');
  assert.equal(uploads[1][2].get('sentence_id'), '17');
  assert.equal(uploads[1][2].get('article_id'), null);
  assert.equal(uploads[2][0], '/api/attempts/first/retries?retry_segment_id=0');
  assert.equal(uploads[2][2].get('sentence_id'), null);
  assert.equal(uploads[2][2].get('file').name, 'reading.m4a');
});
