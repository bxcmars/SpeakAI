from contextlib import contextmanager
from http.client import HTTPConnection
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
import unittest
import wave

from document_fixtures import DOCX_TEXT, PDF_FIRST, PDF_LAST, docx_fixture, pdf_fixture


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "I usually read aloud after class. It helps me notice the words I miss."


def raw_request(port, method, path, body=None, content_type=None, headers=None, *, chunked=False):
    if isinstance(body, dict):
        body = json.dumps(body).encode("utf-8")
        content_type = "application/json"
    headers = dict(headers or {})
    if content_type:
        headers["Content-Type"] = content_type
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers, encode_chunked=chunked)
        response = connection.getresponse()
        return response.status, response.headers, response.read()
    finally:
        connection.close()


def request(port, method, path, body=None, content_type=None):
    status, _, raw = raw_request(port, method, path, body, content_type)
    return status, json.loads(raw)


def upload(port, filename, text):
    boundary = "speakai-test-boundary"
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    )
    body = header.encode("ascii") + text + f"\r\n--{boundary}--\r\n".encode("ascii")
    return request(port, "POST", "/api/imports", body, f"multipart/form-data; boundary={boundary}")


def create_wav_test_app():
    from server.demo import DemoAudio
    from server.main import app

    def synthesize(_demo, text):
        # Put the selected text in PCM test bytes so the response identifies the exact input.
        buffer = BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 1, 24_000, 0, "NONE", "not compressed"))
            audio.writeframes(text.encode("utf-8"))
        return buffer.getvalue()

    DemoAudio._synthesize = synthesize
    return app


@contextmanager
def running_server(database, *, local_directory=None, factory=None):
    environment = dict(os.environ, SPEAKAI_DB_PATH=str(database), PYTHONIOENCODING="utf-8")
    if local_directory is not None:
        environment["SPEAKAI_LOCAL_DIR"] = str(local_directory)
    application = ["server.main:app"]
    if factory:
        application = ["--app-dir", "tests", "--factory", factory]
    process = subprocess.Popen(
        [sys.executable, "-B", "-m", "uvicorn", *application, "--host", "127.0.0.1", "--port", "0"],
        cwd=ROOT, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8",
    )
    messages = Queue()

    def read_output():
        for line in process.stdout:
            messages.put(line)
        messages.put(None)

    reader = Thread(target=read_output, daemon=True)
    reader.start()
    try:
        output = []
        deadline = monotonic() + 10
        while (remaining := deadline - monotonic()) > 0:
            try:
                line = messages.get(timeout=remaining)
            except Empty:
                break
            if line is None:
                break
            output.append(line)
            match = re.search(r"Uvicorn running on http://127\.0\.0\.1:(\d+)", line)
            if match:
                port = int(match[1])
                if request(port, "GET", "/api/health") != (200, {"status": "ok"}):
                    raise AssertionError("Article API is not healthy")
                yield port
                return
        raise AssertionError("Article API did not start:\n" + "".join(output))
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        reader.join(timeout=5)
        process.stdout.close()


class ArticleApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "library.sqlite3"

    def test_root_redirects_to_formal_app(self):
        with running_server(self.database) as port:
            for method in ("GET", "HEAD"):
                with self.subTest(method=method):
                    status, headers, _ = raw_request(port, method, "/")
                    self.assertEqual(status, 307)
                    self.assertEqual(headers["Location"], "/app/")
            status, _, page = raw_request(port, "GET", "/app/")
            self.assertEqual(status, 200)
            self.assertIn(b'id="primary-nav"', page)

    def test_reload_fetches_current_ui_even_with_cached_validators(self):
        with running_server(self.database) as port:
            for path in ("/app/", "/app/styles.css", "/app/app.mjs", "/app/training.mjs",
                         "/app/icons.svg", "/recording-check/recording.mjs"):
                with self.subTest(path=path):
                    _, headers, original = raw_request(port, "GET", path)
                    self.assertEqual(headers["Cache-Control"], "no-store")
                    cached = {"If-None-Match": headers["ETag"], "If-Modified-Since": headers["Last-Modified"]}
                    status, fresh, body = raw_request(port, "GET", path, headers=cached)
                    self.assertEqual(status, 200)
                    self.assertEqual(fresh["Cache-Control"], "no-store")
                    self.assertTrue(body)
                    self.assertEqual(body, original)

    def test_save_edit_and_read_both_versions_after_service_restart(self):
        edit = SAMPLE.replace("class", "school")
        with running_server(self.database) as port:
            status, first = request(port, "POST", "/api/articles", {"title": "Reading", "body": SAMPLE})
            self.assertEqual(status, 201)
            article_url = f"/api/articles/{first['article_id']}"
            status, second = request(
                port, "POST", f"{article_url}/versions", {"title": "Reading after school", "body": edit},
            )
            self.assertEqual(status, 201)
            self.assertNotEqual(first["version_id"], second["version_id"])
            self.assertEqual((first["version"], second["version"]), (1, 2))

        with running_server(self.database) as port:
            self.assertEqual(request(port, "GET", article_url), (200, second))
            self.assertEqual(
                request(port, "GET", f"{article_url}?version_id={first['version_id']}"), (200, first),
            )
            self.assertEqual((first["body"], second["body"]), (SAMPLE, edit))
            self.assertEqual(request(port, "GET", "/api/articles"), (200, [{
                "article_id": first["article_id"], "version_id": second["version_id"],
                "version": 2, "title": "Reading after school",
            }]))

    def test_txt_upload_previews_utf8_text_without_creating_an_article(self):
        with running_server(self.database) as port:
            text = "I read (aloud).\r\nIt helps."
            self.assertEqual(
                upload(port, "lesson.TXT", b"\xef\xbb\xbf" + text.encode("utf-8")),
                (200, {"filename": "lesson.TXT", "text": text}),
            )
            self.assertEqual(request(port, "GET", "/api/articles"), (200, []))
            self.assertEqual(upload(port, "lesson.html", b"Hello")[0], 415)
            invalid = upload(port, "broken.txt", b"\xff\xfe")
            empty = upload(port, "empty.txt", b" \r\n")
            self.assertEqual(invalid[0], 422)
            self.assertEqual(empty[0], 422)
            self.assertNotEqual(invalid[1]["detail"], empty[1]["detail"])

    def test_docx_preview_keeps_text_and_tables_in_order_then_saves_corrected_draft(self):
        with running_server(self.database) as port:
            status, draft = upload(port, "lesson.DOCX", docx_fixture())
            self.assertEqual((status, draft), (200, {"filename": "lesson.DOCX", "text": DOCX_TEXT}))
            hyphen = docx_fixture('''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                <w:body><w:p><w:r><w:t>well</w:t><w:noBreakHyphen/><w:t>known</w:t>
                  <w:tab/><w:t>term</w:t></w:r></w:p></w:body></w:document>''')
            self.assertEqual(upload(port, "hyphen.docx", hyphen),
                             (200, {"filename": "hyphen.docx", "text": "well\u2011known\tterm"}))
            self.assertEqual(request(port, "GET", "/api/articles"), (200, []))
            corrected = draft["text"].replace("\n\nReading\tReview", "").replace("class", "school")
            status, article = request(port, "POST", "/api/articles", {"title": "Edited draft", "body": corrected})
            self.assertEqual(status, 201)
        with running_server(self.database) as port:
            status, saved = request(port, "GET", f"/api/articles/{article['article_id']}?version_id={article['version_id']}")
            self.assertEqual((status, saved["body"]), (200, corrected))
            self.assertEqual([segment["text"] for segment in saved["retry_segments"]],
                             ["I usually read aloud after school.", PDF_LAST])

    def test_pdf_bounds_decompressed_page_size(self):
        with running_server(self.database) as port:
            small_upload = pdf_fixture(" " * (2 * 1024 * 1024 + 1), compressed=True)
            self.assertLess(len(small_upload), 15_000)
            status, detail = upload(port, "large-page.pdf", small_upload)
            self.assertEqual(status, 413)
            self.assertIn("页面内容过大", detail["detail"])

    def test_pdf_rejects_oversized_embedded_text_instead_of_returning_a_partial_page(self):
        with running_server(self.database) as port:
            status, draft = upload(port, "normal-form.pdf", pdf_fixture(PDF_FIRST, form_text=PDF_LAST))
            self.assertEqual((status, draft), (200, {"filename": "normal-form.pdf", "text": f"{PDF_FIRST}\n{PDF_LAST}"}))
            contents = pdf_fixture(PDF_FIRST, form_text=" " * (2 * 1024 * 1024 + 1))
            self.assertEqual(upload(port, "large-form.pdf", contents)[0], 413)

    def test_pdf_previews_text_pages_and_reports_image_only_pages(self):
        with running_server(self.database) as port:
            status, draft = upload(port, "book.pdf", pdf_fixture(PDF_FIRST, None, PDF_LAST))
            self.assertEqual((status, draft),
                             (200, {"filename": "book.pdf", "text": f"{PDF_FIRST}\n\n{PDF_LAST}", "skipped_pages": [2]}))
            self.assertEqual(upload(port, "text.PDF", pdf_fixture(PDF_FIRST)),
                             (200, {"filename": "text.PDF", "text": PDF_FIRST}))
            status, scan = upload(port, "scan.pdf", pdf_fixture(None))
            self.assertEqual(status, 422)
            self.assertIn("扫描", scan["detail"])
            self.assertEqual(request(port, "GET", "/api/articles"), (200, []))

    def test_invalid_or_oversized_documents_leave_library_unchanged(self):
        dtd = b'<!DOCTYPE test [<!ENTITY word "expanded">]><document>&word;</document>'
        with running_server(self.database) as port:
            for name, contents in (("lesson.docx", b"not a ZIP"), ("dtd.docx", docx_fixture(dtd)),
                                   ("broken.pdf", b"%PDF-not-a-document")):
                with self.subTest(name=name):
                    self.assertEqual(upload(port, name, contents)[0], 422)
            self.assertEqual(upload(port, "large.txt", b"x" * (10 * 1024 * 1024 + 1))[0], 413)
            self.assertEqual(request(port, "GET", "/api/articles"), (200, []))

    def test_import_rejects_oversized_request_before_waiting_for_body(self):
        with running_server(self.database) as port:
            status, _, _ = raw_request(port, "POST", "/api/imports", b"",
                                       "multipart/form-data; boundary=oversize-fixture",
                                       headers={"Content-Length": str(11 * 1024 * 1024)})
            self.assertEqual(status, 413)

    def test_import_bounds_chunked_uploads_without_content_length(self):
        def chunks():
            yield (b'--test\r\nContent-Disposition: form-data; name="file"; filename="large.txt"\r\n'
                   b'Content-Type: text/plain\r\n\r\n')
            block = b"x" * (1024 * 1024)
            yield from (block for _ in range(10))
            yield b"x" * (64 * 1024)
            yield b"\r\n--test--\r\n"

        with running_server(self.database) as port:
            status, _, _ = raw_request(port, "POST", "/api/imports", chunks(), "multipart/form-data; boundary=test", chunked=True)
            self.assertEqual(status, 413)

    def test_versions_belong_to_their_article_and_blank_saves_fail(self):
        with running_server(self.database) as port:
            _, one = request(port, "POST", "/api/articles", {"title": "One", "body": SAMPLE})
            _, two = request(port, "POST", "/api/articles", {"title": "Two", "body": "Another article."})
            other_version = f"/api/articles/{one['article_id']}?version_id={two['version_id']}"
            self.assertEqual(request(port, "GET", other_version)[0], 404)
            self.assertEqual(request(port, "GET", "/api/articles/999")[0], 404)
            fields = {"title": "Missing", "body": SAMPLE}
            self.assertEqual(request(port, "POST", "/api/articles/999/versions", fields)[0], 404)
            self.assertEqual(request(port, "POST", "/api/articles", {"title": "Blank", "body": "  "})[0], 422)

    def test_demo_validates_sentence_and_version_before_checking_models(self):
        fields = {"title": "Reading", "body": SAMPLE}
        with running_server(self.database, local_directory=Path(self.temp.name) / "empty") as port:
            _, article = request(port, "POST", "/api/articles", fields)
            article_url = f"/api/articles/{article['article_id']}"
            _, revision = request(port, "POST", f"{article_url}/versions", fields)
            _, other = request(port, "POST", "/api/articles", fields)
            sentence = next(item for item in article["segments"] if item["kind"] == "sentence")
            word = next(item for item in article["segments"] if item["kind"] == "word")

            def demo(version_id, segment_id):
                path = f"{article_url}/versions/{version_id}/sentences/{segment_id}/demo"
                return request(port, "GET", path)

            self.assertEqual(demo(revision["version_id"], sentence["id"])[0], 404)
            self.assertEqual(demo(other["version_id"], sentence["id"])[0], 404)
            self.assertEqual(demo(article["version_id"], word["id"])[0], 404)
            status, result = demo(article["version_id"], sentence["id"])
            self.assertEqual(status, 503)
            self.assertIn("kokoro-v1.0.onnx", result["detail"])
            self.assertEqual(request(port, "GET", "/api/health"), (200, {"status": "ok"}))

    def test_demo_serves_wav_for_each_saved_version_and_supports_byte_ranges(self):
        local = Path(self.temp.name) / "local"
        model = local / "models/tts/kokoro"
        model.mkdir(parents=True)
        for filename in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
            (model / filename).write_bytes(b"fixture")
        with running_server(self.database, local_directory=local, factory="test_article_api:create_wav_test_app") as port:
            _, original = request(port, "POST", "/api/articles", {"title": "Reading", "body": SAMPLE})
            parent = f"/api/articles/{original['article_id']}"
            _, edit = request(
                port, "POST", f"{parent}/versions", {"title": "Edit", "body": SAMPLE.replace("class", "school")},
            )
            for revision, expected in ((original, b"class."), (edit, b"school.")):
                sentence = next(item for item in revision["segments"] if item["kind"] == "sentence")
                uri = f"{parent}/versions/{revision['version_id']}/sentences/{sentence['id']}/demo"
                status, headers, audio = raw_request(port, "GET", uri)
                self.assertEqual((status, headers["Content-Type"]), (200, "audio/wav"))
                with wave.open(BytesIO(audio)) as wav:
                    self.assertEqual(wav.readframes(wav.getnframes()), b"I usually read aloud after " + expected)
                status, _, header = raw_request(port, "GET", uri, headers={"Range": "bytes=0-43"})
                self.assertEqual((status, header), (206, audio[:44]))
