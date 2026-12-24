from array import array
from contextlib import closing
from io import BytesIO
import json
from math import ceil, floor
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

from test_article_api import SAMPLE, raw_request, request, running_server


def create_asr_test_app():
    from server.asr import Transcription, Word
    from server.parakeet import ParakeetAsr
    from server.main import app

    def transcribe(_engine, recording):
        with wave.open(str(recording)) as audio:
            seconds = audio.getnframes() / audio.getframerate()
        text = SAMPLE if seconds >= 8 else SAMPLE.split(". ", 1)[0]
        if seconds >= 4:
            text = text.replace("aloud ", "")
        words = text.lower().replace(".", "").split()
        timed = tuple(Word(word, index * 0.5, index * 0.5 + 0.4) for index, word in enumerate(words))
        return Transcription(" ".join(words), timed, {"engine": "fixture"})

    ParakeetAsr.transcribe = transcribe
    return app


def recording_fixture(seconds=8):
    buffer = BytesIO()
    signal = array("h", (index % 65521 - 32760 for index in range(seconds * 16_000)))
    if sys.byteorder != "little":
        signal.byteswap()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        wav.writeframes(signal.tobytes())
    return buffer.getvalue()


def post_recording(port, article, data):
    return post_audio(port, "/api/attempts", {name: article[name] for name in ("article_id", "version_id")}, data)


def post_audio(port, url, fields, data):
    boundary = "speakai-first-reading-fixture"
    form = []
    for name, value in fields.items():
        form.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    form.extend([
        (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="reading.wav"\r\n'
         'Content-Type: audio/wav\r\n\r\n').encode(),
        data, f"\r\n--{boundary}--\r\n".encode(),
    ])
    status, _, response = raw_request(port, "POST", url, b"".join(form),
                                      f"multipart/form-data; boundary={boundary}")
    return status, json.loads(response)


class FirstReadingApiTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.local = Path(root.name)
        self.database = self.local / "test.sqlite3"

    def test_selected_first_reading(self):
        factory = "test_first_reading_api:create_asr_test_app"
        with running_server(self.database, local_directory=self.local, factory=factory) as port:
            body = "Other words.\n\n" + SAMPLE
            _, article = request(port, "POST", "/api/articles", {"title": "Reading", "body": body})
            fields = {k: article[k] for k in ("article_id", "version_id")}
            for kind, text in (("segment", SAMPLE.split(". ")[0]), ("paragraph", SAMPLE), ("word", "read")):
                parts = article["retry_segments"] if kind == "segment" else article["segments"]
                part = next(p for p in parts if p["text"].startswith(text) and
                            (kind == "segment" or p["kind"] == kind))
                path = f"/api/attempts?first_kind={kind}&first_id={part['id']}"
                status, report = post_audio(port, path, fields, recording_fixture(8 if kind == "paragraph" else 4))
                self.assertEqual(status, 201, report)
                self.assertEqual(report["scope"], "selection")
                status, score = request(port, "GET", "/api/attempts/" + report["attempt_id"] + "/r003")
                self.assertEqual(status, 200)
                self.assertEqual(score["range"], [part["start"], part["end"]])
                retries_url = f"/api/attempts/{report['attempt_id']}/retries"
                unrelated = article["retry_segments"][0]
                self.assertEqual(post_audio(port, retries_url + f"?retry_segment_id={unrelated['id']}",
                                            {}, recording_fixture(3))[0], 422)
                if kind == "word":
                    sentences = [s for s in article["segments"] if s["kind"] == "sentence"]
                    self.assertEqual(post_audio(port, retries_url, {"sentence_id": sentences[0]["id"]},
                                                recording_fixture(3))[0], 422)
                    status, retry = post_audio(port, retries_url, {"sentence_id": sentences[1]["id"]},
                                               recording_fixture(3))
                    self.assertEqual(status, 201, retry)
                    self.assertEqual(retry["first_attempt_id"], report["attempt_id"])
                if kind == "segment":
                    self.assertEqual(score["engine"], "R003.9")
                    status, retry = post_audio(port, f"/api/attempts/{report['attempt_id']}/retries?retry_segment_id={part['id']}",
                                               {}, recording_fixture(3))
                    self.assertEqual(status, 201, retry)
                    self.assertEqual(retry["first_attempt_id"], report["attempt_id"])
                self.assertEqual((report["start_offset"], report["end_offset"]), (part["start"], part["end"]))
                self.assertEqual([f["expected"] for f in report["findings"] if f["kind"] == "suspected_omission"],
                                 [] if kind == "word" else ["aloud"])
                self.assertTrue(report["word_timings"])
                self.assertTrue(all(part["start"] <= w["start_offset"] < w["end_offset"] <= part["end"]
                                    for w in report["word_timings"]))
                self.assertEqual(request(port, "GET", "/api/attempts/" + report["attempt_id"]), (200, report))
            self.assertEqual(post_audio(port, "/api/attempts?first_kind=word&first_id=-1", fields,
                                        recording_fixture(4))[0], 422)

    def test_recording_and_omission_evidence_survive_restart_with_original_version(self):
        with running_server(self.database) as port:
            _, first = request(port, "POST", "/api/articles", {"title": "Reading", "body": SAMPLE})
        # Keep the article data while simulating the database schema from the previous release.
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("DROP TABLE IF EXISTS attempts")
            db.execute("PRAGMA user_version = 1")

        factory = "test_first_reading_api:create_asr_test_app"
        with running_server(self.database, local_directory=self.local, factory=factory) as port:
            article_url = f"/api/articles/{first['article_id']}"
            _, edit = request(port, "POST", f"{article_url}/versions", {"title": "Edit", "body": SAMPLE.replace("aloud ", "")})
            sample = recording_fixture()
            status, reading = post_recording(port, first, sample)
            self.assertEqual(status, 201)
            self.assertEqual(reading["version_id"], first["version_id"])
            saved_url = "/api/attempts/" + reading["attempt_id"]
            before = request(port, "GET", saved_url)[1]
            status, preview = request(port, "POST", saved_url + "/transcript-preview")
            self.assertEqual(status, 200)
            self.assertEqual(preview["text"], reading["transcript"])
            self.assertIn("read", [w["text"] for w in preview["matches"]])
            self.assertEqual(request(port, "GET", saved_url)[1], before)
            self.assertNotEqual(reading["version_id"], edit["version_id"])
            self.assertEqual(len(reading["findings"]), 1)
            finding = reading["findings"][0]
            expected = next(word for word in first["segments"] if word["text"] == "aloud")
            self.assertEqual((finding["kind"], finding["expected"], finding["word_id"]),
                             ("suspected_omission", "aloud", expected["id"]))
            self.assertEqual(finding["context"], {"start_seconds": 1.0, "end_seconds": 2.4, "text": "read after"})
            timing = next(item for item in reading["word_timings"] if item["text"] == "read")
            self.assertNotIn("aloud", [item["text"] for item in reading["word_timings"]])
            self.assertEqual((timing["start_seconds"], timing["end_seconds"]), (1.0, 1.4))
            self.assertEqual(first["body"][timing["start_offset"]:timing["end_offset"]], "read")
        with running_server(self.database, local_directory=self.local, factory=factory) as port:
            self.assertEqual(request(port, "GET", f"/api/attempts/{reading['attempt_id']}"), (200, reading))
            status, headers, full = raw_request(port, "GET", reading["audio_url"])
            self.assertEqual((status, headers["Content-Type"]), (200, "audio/wav"))
            status, _, clip = raw_request(port, "GET", finding["audio_url"])
            self.assertEqual(status, 200)
            with wave.open(BytesIO(full)) as original, wave.open(BytesIO(clip)) as replay:
                rate = original.getframerate()
                first_sample = floor(finding["context"]["start_seconds"] * rate)
                last_sample = ceil(finding["context"]["end_seconds"] * rate)
                original.setpos(first_sample)
                self.assertEqual(replay.readframes(replay.getnframes()), original.readframes(last_sample - first_sample))
            saved = self.local / "audio" / "attempts" / reading["attempt_id"] / "original.wav"
            self.assertEqual(saved.read_bytes(), sample)
            status, _, word_clip = raw_request(port, "GET", timing["audio_url"])
            self.assertEqual(status, 200)
            with wave.open(BytesIO(full)) as original, wave.open(BytesIO(word_clip)) as replay:
                rate = original.getframerate()
                original.setpos(round(0.4 * rate))
                self.assertEqual(replay.getnframes(), round(1.6 * rate))
                self.assertEqual(replay.readframes(replay.getnframes()), original.readframes(replay.getnframes()))
            absent = f"/api/attempts/{reading['attempt_id']}/words/{finding['word_id']}/audio"
            self.assertEqual(raw_request(port, "GET", absent)[0], 404)

    def test_rejects_bad_audio_wrong_version_and_missing_model(self):
        with running_server(self.database, local_directory=self.local) as port:
            _, one = request(port, "POST", "/api/articles", {"title": "One", "body": SAMPLE})
            _, two = request(port, "POST", "/api/articles", {"title": "Two", "body": SAMPLE})
            self.assertEqual(post_recording(port, {**one, "version_id": two["version_id"]}, recording_fixture())[0], 404)
            self.assertEqual(post_recording(port, one, b"not audio")[0], 422)
            self.assertEqual(post_recording(port, one, recording_fixture())[0], 503)
            self.assertEqual(request(port, "GET", "/api/health"), (200, {"status": "ok"}))
            self.assertEqual(list((self.local / "audio/attempts").glob("*")), [])

    def test_rejects_an_oversized_request_before_waiting_for_the_upload(self):
        with running_server(self.database, local_directory=self.local) as port:
            status, _, _ = raw_request(port, "POST", "/api/attempts", b"",
                                       "multipart/form-data; boundary=oversize-fixture",
                                       headers={"Content-Length": str(26 * 1024 * 1024)})
            self.assertEqual(status, 413)


class OmissionContextTests(unittest.TestCase):
    def test_preserves_accented_words_and_original_character_offsets(self):
        from server.reading import _reference
        from server.text import article_segments

        body = "I visited a café today."
        segments = [{"id": index, "kind": kind, "start": start, "end": end, "text": body[start:end]}
                    for index, (kind, start, end) in enumerate(article_segments(body))]
        word = _reference({"segments": segments})[3]
        self.assertEqual((word.text, word.start, word.end), ("café", 12, 16))

    def test_uses_neighboring_sentences_when_an_entire_sentence_is_missing(self):
        from server.asr import Word
        from server.reading import ReferenceWord, _align, _context

        reference = [ReferenceWord(index, sentence, text, 0, len(text)) for index, (sentence, text) in enumerate(
            ((1, "first"), (2, "skipped"), (2, "sentence"), (3, "last")),
        )]
        matched, omitted, _ = _align(reference, (Word("first", 0.1, 0.6), Word("last", 1.5, 1.8)))
        self.assertEqual(omitted, [1, 2])
        for index in omitted:
            self.assertEqual(_context(index, reference, matched, 2.0),
                             {"start_seconds": 0.1, "end_seconds": 2.0, "text": "first last"})

    def test_keeps_the_tail_of_the_sentence_before_a_brief_pause(self):
        from server.asr import Word
        from server.reading import ReferenceWord, _align, _context

        reference = [ReferenceWord(index, sentence, text, 0, len(text)) for index, (sentence, text) in enumerate(
            ((1, "read"), (1, "aloud"), (1, "after"), (1, "class"), (2, "it")),
        )]
        spoken = (Word("read", 1.6, 2.22), Word("after", 2.22, 2.76), Word("class", 2.76, 3.40), Word("it", 4.28, 4.30))
        matched, omitted, _ = _align(reference, spoken)
        self.assertEqual(omitted, [1])
        self.assertEqual(_context(1, reference, matched, 8.0),
                         {"start_seconds": 1.6, "end_seconds": 4.18, "text": "read after"})


class WordTimingTests(unittest.TestCase):
    def test_ambiguous_repetitions_do_not_get_word_timings(self):
        from server.asr import Word
        from server.reading import ReferenceWord, _align

        for expected, actual in ((("go", "go", "home"), ("go", "home")),
                                 (("go", "home"), ("go", "go", "home"))):
            reference = [ReferenceWord(index, 0, text, 0, len(text)) for index, text in enumerate(expected)]
            spoken = tuple(Word(text, index, index + 0.4) for index, text in enumerate(actual))
            _, _, stable = _align(reference, spoken)
            self.assertEqual(stable, {len(expected) - 1: len(actual) - 1})

    def test_requires_valid_ordered_intervals_for_each_part_of_a_word(self):
        from server.asr import Word
        from server.reading import _align, _reference, _word_timings
        from server.text import article_segments

        body = "🙂 Re-enter at 3.5, then stop there."
        segments = [{"id": index, "kind": kind, "start": start, "end": end, "text": body[start:end]}
                    for index, (kind, start, end) in enumerate(article_segments(body))]
        reference = _reference({"segments": segments})
        recognized = (Word("re", 0.1, 0.2), Word("enter", 0.2, 0.7), Word("at", 0.6, 0.9),
                      Word("3", 0.9, 1.0), Word("5"), Word("then", 1.3, 1.5),
                      Word("stop", 1.5, 1.5), Word("there", 1.6, 3.0))
        _, _, stable = _align(reference, recognized)
        timings = _word_timings(body, reference, recognized, stable, 2.0, "/test")
        self.assertEqual([(word["text"], word["start_offset"], word["end_offset"]) for word in timings],
                         [("Re-enter", 2, 10), ("then", 19, 23)])
        self.assertEqual([(word["start_seconds"], word["end_seconds"]) for word in timings], [(0.1, 0.7), (1.3, 1.5)])
        self.assertEqual([(word["context"]["start_sample"], word["context"]["end_sample"]) for word in timings],
                         [(0, 20_800), (11_200, 32_000)])

    def test_compound_cannot_span_intervening_speech_or_a_long_gap(self):
        from server.asr import Word
        from server.reading import ReferenceWord, _align, _word_timings

        reference = [ReferenceWord(1, 0, "re", 0, 2), ReferenceWord(1, 0, "enter", 3, 8)]
        first = Word("re", 0.1, 0.2)
        for spoken in ((first, Word("uh", 0.2, 0.3), Word("enter", 0.3, 0.5)),
                       (first, Word("enter", 2.0, 2.4))):
            _, _, stable = _align(reference, spoken)
            self.assertEqual(_word_timings("re-enter", reference, spoken, stable, 3.0, "/test"), [])

    def test_keeps_decomposed_characters_outside_partial_word_buttons(self):
        from server.asr import Word
        from server.reading import ReferenceWord, _word_timings

        body = "Cafe\u0301 opens."
        reference = [ReferenceWord(1, 0, "Cafe", 0, 4), ReferenceWord(2, 0, "opens", 6, 11)]
        spoken = (Word("cafe", 0.1, 0.4), Word("opens", 0.5, 0.9))
        timings = _word_timings(body, reference, spoken, {0: 0, 1: 1}, 1.0, "/test")
        self.assertEqual([word["text"] for word in timings], ["opens"])
