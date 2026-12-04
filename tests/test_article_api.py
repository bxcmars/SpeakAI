from contextlib import contextmanager
from http.client import HTTPConnection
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


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "I usually read aloud after class. It helps me notice the words I miss."


def request(port, method, path, body=None, content_type=None):
    if isinstance(body, dict):
        body = json.dumps(body).encode("utf-8")
        content_type = "application/json"
    headers = {"Content-Type": content_type} if content_type else {}
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()


def upload(port, filename, text):
    boundary = "speakai-test-boundary"
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: text/plain\r\n\r\n"
    )
    body = header.encode("ascii") + text + f"\r\n--{boundary}--\r\n".encode("ascii")
    return request(port, "POST", "/api/imports", body, f"multipart/form-data; boundary={boundary}")


@contextmanager
def running_server(database):
    environment = dict(os.environ, SPEAKAI_DB_PATH=str(database), PYTHONIOENCODING="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-B", "-m", "uvicorn", "server.main:app", "--host", "127.0.0.1", "--port", "0"],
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
            self.assertEqual(upload(port, "lesson.pdf", b"Hello")[0], 415)
            invalid = upload(port, "broken.txt", b"\xff\xfe")
            empty = upload(port, "empty.txt", b" \r\n")
            self.assertEqual(invalid[0], 422)
            self.assertEqual(empty[0], 422)
            self.assertNotEqual(invalid[1]["detail"], empty[1]["detail"])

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
