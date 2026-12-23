"""Local HTTP interface for the SpeakAI article library and speech tools."""

from contextlib import asynccontextmanager
from functools import lru_cache
import json
import logging
import subprocess
import os
from pathlib import Path, PureWindowsPath
from threading import Lock
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as FormUpload
from starlette.formparsers import MultiPartException, MultiPartParser

from .asr import MAX_BYTES, AsrUnavailable, RecordingError, clip_recording, clip_recording_samples
from .comparison import compare_readings
from .demo import DEFAULT_DEMO_VOICE, DemoUnavailable, DemoVoice, continuous_wav
from .imports import MAX_IMPORT_BYTES, ArticleImportError, preview_document
from .progress import progress_series, recommended_practice
from .pronunciation_calibration import ARTICLE_SCORE_SCOPE, SHORT_SENTENCE_SCOPE
from .pronunciada_product import public_assessment
from .pronunciada_provider import MODEL
from .pronunciada_shadow import ShadowQueue
from . import r003
from .reading import ReadingAttempts, SentenceRetry, demo_word_timings, retry_comparison
from .speech import SpeechProviders, configured_providers
from .storage import ArticleDeleted, ArticleStore


_DEFAULT_LOCAL_DIR = Path(__file__).resolve().parents[1] / "local"
_LOGGER = logging.getLogger(__name__)
_MULTIPART_OVERHEAD = 64 * 1024


class _FreshWebFiles(StaticFiles):
    # Stable asset URLs are reused across local upgrades, including nested JS imports.
    def file_response(self, full_path, stat_result, scope, status_code=200):
        return FileResponse(full_path, stat_result=stat_result, status_code=status_code,
                            headers={"Cache-Control": "no-store"})


class Flag(BaseModel):
    selected: bool


class WordState(BaseModel):
    status: Literal["review", "focus", "mastered"]


class ArticleInput(BaseModel):
    title: str
    body: str

    @field_validator("title", "body")
    @classmethod
    def _require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("请输入文章标题和正文。")
        return value


def _article_store(request: Request) -> ArticleStore:
    return request.app.state.articles


Store = Annotated[ArticleStore, Depends(_article_store)]


class _OversizedUpload(MultiPartException):
    pass


@asynccontextmanager
async def _upload_form(request: Request, *, file_limit: int, max_fields: int,
                       wrong_type: str, too_large: str, invalid_form: str):
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "multipart/form-data":
        raise HTTPException(415, wrong_type)
    body_limit = file_limit + _MULTIPART_OVERHEAD
    if int(request.headers.get("content-length", "0")) > body_limit:
        raise HTTPException(413, too_large)

    async def bounded_stream():
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > body_limit:
                raise _OversizedUpload(too_large)
            yield chunk

    try:
        form = await MultiPartParser(request.headers, bounded_stream(), max_files=1,
                                     max_fields=max_fields, max_part_size=128).parse()
    except _OversizedUpload as error:
        raise HTTPException(413, too_large) from error
    except MultiPartException as error:
        raise HTTPException(422, invalid_form) from error
    try:
        yield form
    finally:
        await form.close()


@asynccontextmanager
async def _attempt_form(request: Request, *id_fields: str):
    too_large = "录音超过 25 MiB，请缩短录音后再提交。"
    async with _upload_form(request, file_limit=MAX_BYTES, max_fields=len(id_fields),
                            wrong_type="请用 multipart/form-data 提交录音。", too_large=too_large,
                            invalid_form="请提交朗读范围和一个录音文件。") as form:
        try:
            ids = tuple(int(form[field]) for field in id_fields)
            file = form["file"]
        except (KeyError, TypeError, ValueError) as error:
            raise HTTPException(422, "请提交有效的朗读范围和录音文件。") from error
        if not isinstance(file, FormUpload):
            raise HTTPException(422, "请提交录音文件。")
        if file.size is not None and file.size > MAX_BYTES:
            raise HTTPException(413, too_large)
        yield ids, file


def _get_sentence(version: dict, sentence_id: int) -> dict:
    sentence = next((segment for segment in version["segments"]
                     if segment["id"] == sentence_id and segment["kind"] == "sentence"), None)
    if sentence is None:
        raise HTTPException(404, "找不到这个版本中的指定句子。")
    return sentence


def _get_retry_segment(version: dict, segment_id: int) -> dict:
    segment = next((item for item in version["retry_segments"] if item["id"] == segment_id), None)
    if segment is None:
        raise HTTPException(404, "找不到这个版本中的指定重读句段。")
    return segment


def create_app(database_path: Path, *, local_directory: Path = _DEFAULT_LOCAL_DIR,
               providers: SpeechProviders | None = None) -> FastAPI:
    providers = providers or configured_providers(local_directory, os.environ)
    demo_audio = providers.demo

    @lru_cache(maxsize=1)
    def _pronunciation_analyzer():
        from .pronunciation import PronunciationAnalyzer

        return PronunciationAnalyzer(local_directory)

    def review_anchors(path, candidates):
        return _pronunciation_analyzer().review_anchors(path, candidates)

    attempts = ReadingAttempts(local_directory, providers.asr, providers.pauses, review_anchors)
    reference_enabled = os.environ.get("SPEAKAI_PRONUNCIADA_REFERENCE") == "1"
    shadow_enabled = reference_enabled or os.environ.get("SPEAKAI_PRONUNCIADA_SHADOW") == "1"
    manual_reference = not shadow_enabled and "SPEAKAI_PRONUNCIADA_REFERENCE" not in os.environ
    reference_lock = Lock()
    shadow_cache = Path(os.environ.get("SPEAKAI_PRONUNCIADA_CACHE", local_directory / "models" / "pronunciada"))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.articles = ArticleStore(database_path)
        shadow = ShadowQueue(local_directory, shadow_cache) if shadow_enabled else None
        application.state.shadow = shadow
        queue = ShadowQueue(local_directory, shadow_cache, manual=True) if manual_reference else shadow
        application.state.learning = queue
        try:
            if queue is not None:
                try:
                    await run_in_threadpool(queue.resume, application.state.articles, attempts)
                except Exception:
                    _LOGGER.exception("Could not resume queued shadow work")
            yield
        finally:
            if queue is not None:
                await run_in_threadpool(queue.close)

    api = FastAPI(title="SpeakAI", lifespan=lifespan, docs_url=None, redoc_url=None)
    web_directory = Path(__file__).resolve().parents[1] / "web"
    api.mount("/recording-check", _FreshWebFiles(directory=web_directory / "recording-check", html=True), name="recording-check")
    api.mount("/app", _FreshWebFiles(directory=web_directory / "app", html=True), name="app")

    @api.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/app/")

    @api.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.post("/api/imports")
    async def preview_import(request: Request) -> dict:
        too_large = "文件超过 10 MiB，请拆分后再导入。"
        async with _upload_form(request, file_limit=MAX_IMPORT_BYTES, max_fields=0,
                                wrong_type="请用 multipart/form-data 上传文档。", too_large=too_large,
                                invalid_form="请上传一个文件。") as form:
            file = form.get("file")
            if not isinstance(file, FormUpload):
                raise HTTPException(422, "请上传一个文件。")
            filename = PureWindowsPath(file.filename or "").name
            if file.size is not None and file.size > MAX_IMPORT_BYTES:
                raise HTTPException(413, too_large)
            content = await file.read(MAX_IMPORT_BYTES + 1)
            if len(content) > MAX_IMPORT_BYTES:
                raise HTTPException(413, too_large)
            try:
                return await run_in_threadpool(preview_document, filename, content)
            except ArticleImportError as error:
                raise HTTPException(error.status, str(error)) from error

    @api.post("/api/articles", status_code=201)
    def create_article(data: ArticleInput, store: Store) -> dict:
        return store.create(data.title, data.body)

    @api.post("/api/articles/{article_id}/versions", status_code=201)
    def save_version(article_id: int, data: ArticleInput, store: Store) -> dict:
        try:
            version = store.add_version(article_id, data.title, data.body)
        except ArticleDeleted as error:
            raise HTTPException(409, str(error)) from error
        if version is None:
            raise HTTPException(404, "找不到这篇文章。")
        return version

    @api.get("/api/articles")
    def list_articles(store: Store, deleted: bool = False, include_history: bool = False) -> list[dict]:
        return store.list_articles(deleted, include_history=include_history)

    @api.delete("/api/article-trash")
    def purge_articles(ids: list[int], store: Store, all_deleted: bool = False):
        if not store.purge_articles(ids, all_deleted=all_deleted):
            raise HTTPException(409, "已删除列表已变化，请刷新后再试。")
        return {"removed": len(set(ids))}

    def _set_article_deleted(article_id: int, store: Store, deleted: bool) -> dict:
        if not store.set_deleted(article_id, deleted):
            raise HTTPException(404, "找不到这篇文章。")
        return {"article_id": article_id, "deleted": deleted}

    @api.delete("/api/articles/{article_id}")
    def delete_article(article_id: int, store: Store) -> dict:
        return _set_article_deleted(article_id, store, True)

    @api.post("/api/articles/{article_id}/restore")
    def restore_article(article_id: int, store: Store) -> dict:
        return _set_article_deleted(article_id, store, False)

    @api.get("/api/articles/{article_id}")
    def get_article(article_id: int, store: Store, version_id: int | None = None) -> dict:
        version = store.get(article_id, version_id)
        if version is None:
            raise HTTPException(404, "找不到这篇文章或指定的版本。")
        return version

    @api.get("/api/learning-activity")
    def learning_activity(store: Store):
        return store.learning_activity()

    @api.delete("/api/attempts/{attempt_id}")
    def delete_attempt(attempt_id: str, retry_ids: list[str], store: Store):
        import sqlite3

        try:
            backup = store.clear_history([attempt_id, *retry_ids], target=attempt_id)
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(409, "备份或删除失败，记录已保留。请检查磁盘空间和写入权限。") from error
        if not backup:
            raise HTTPException(409, "这条记录或关联重读已变化，请刷新后重新确认。")
        return {"backup": backup}

    @api.delete("/api/learning-activity")
    def clear_history(attempt_ids: list[str], store: Store):
        import sqlite3

        try:
            backup = store.clear_history(attempt_ids)
        except (OSError, sqlite3.Error) as error:
            raise HTTPException(409, "备份或清空失败，记录已保留。请检查磁盘空间和写入权限。") from error
        if not backup:
            raise HTTPException(409, "学习记录已变化，请刷新后重新确认。")
        return {"backup": backup}

    @api.post("/api/favorites")
    def favorites(legacy: list[int], store: Store):
        return store.favorites(legacy)

    @api.put("/api/articles/{article_id}/favorite")
    def favorite(article_id: int, flag: Flag, store: Store):
        get_article(article_id, store)
        return store.favorites(update=(article_id, flag.selected))

    @api.post("/api/review-words")
    def review_words(store: Store):
        return store.review_words(_read_report)

    @api.put("/api/review-words/{word}")
    def set_word(word: str, state: WordState, store: Store):
        if not store.set_word_status(word, state.status):
            raise HTTPException(404, "词库中没有这个词。")
        return state

    @api.put("/api/tasks/{attempt_id}/{segment_id}/{field}")
    def task_flag(attempt_id: str, segment_id: int, field: Literal["focus", "skipped"], flag: Flag,
                  store: Store, legacy: bool = False):
        if not 0 <= segment_id < 2**63:
            raise HTTPException(404, "无效的任务位置。")
        marks = store.task_marks(attempt_id, (), (segment_id, field, flag.selected), legacy=legacy)
        if segment_id not in marks:
            raise HTTPException(404, "找不到该练习任务。")
        return marks[segment_id]

    @api.get("/api/articles/{article_id}/history")
    def practice_history(article_id: int, store: Store, include_retries: bool = False,
                         before: Annotated[int | None, Query(gt=0, le=2**63 - 1)] = None) -> dict:
        page = store.list_first_readings(article_id, before, include_retries=include_retries)
        if page is None:
            raise HTTPException(404, "找不到这篇文章。")
        versions = {}
        for first in page["attempts"]:
            for item in [first, *first.get("retries", [])]:
                if not attempts.audio_path(item["attempt_id"]).with_name("r003.json").is_file():
                    continue
                vid = first["version_id"]
                if vid not in versions:
                    versions[vid] = get_article(article_id, store, vid)["body"]
                raw = store.get_attempt(item["attempt_id"])
                if raw:
                    points = r003.history_points([json.loads(raw)], versions[vid], attempts.audio_path)
                    if points:
                        item["r003"] = points[0]
        return page

    @api.get("/api/articles/{article_id}/insights")
    def article_insights(article_id: int, store: Store, version_id: int | None = None,
                         first_attempt_id: str | None = None) -> dict:
        article = get_article(article_id, store, version_id)
        readings = []
        acoustic = {}
        for raw, pronunciation in store.first_reports(article["version_id"]):
            report = json.loads(raw)
            readings.append(report)
            if pronunciation is not None:
                analysis = json.loads(pronunciation)
                if analysis.get("scores") is not None:
                    acoustic[report["attempt_id"]] = _current_pronunciation(report, analysis)
        def all_recordings():
            for first_report in readings:
                yield first_report
                for retry in store.list_retries(first_report["attempt_id"]):
                    yield json.loads(retry)

        scores = r003.history_points(all_recordings(), article["body"], attempts.audio_path)
        queue = []
        selected = next((r for r in readings if first_attempt_id is None or r["attempt_id"] == first_attempt_id), None)
        if first_attempt_id is not None and selected is None:
            raise HTTPException(404, "当前文章版本没有这次首读。")
        if selected and not article.get("deleted"):
            first = get_attempt(selected["attempt_id"], store)
            retries = [_read_report(item, store, first) for item in store.list_retries(first["attempt_id"])]
            queue = recommended_practice(article, store.with_reviews(first),
                                         [store.with_reviews(r) for r in retries], limit=None)
            marks = store.task_marks(first["attempt_id"], [task["segment_id"] for task in queue])
            for task in queue:
                task.update(marks[task["segment_id"]])
        return {"version": article["version"], "version_id": article["version_id"],
                "r003_history": scores, "recommendations": queue, **progress_series(readings, acoustic)}

    def _demo_file(segment: dict, voice: DemoVoice) -> Path:
        try:
            if voice == DEFAULT_DEMO_VOICE:
                return demo_audio.wav_for(segment["text"])
            return demo_audio.wav_for(segment["text"], voice=voice)
        except DemoUnavailable as error:
            raise HTTPException(503, str(error)) from error
        except ImportError as error:
            _LOGGER.exception("The local TTS dependencies could not be loaded")
            raise HTTPException(503, "示范音依赖无法加载。请在 SpeakAI 环境检查服务日志。") from error
        except Exception as error:
            _LOGGER.exception("Could not synthesize demo for segment %s", segment["id"])
            raise HTTPException(500, "生成示范音失败。请查看本机服务日志后重试。") from error

    def _demo_response(segment: dict, voice: DemoVoice = DEFAULT_DEMO_VOICE,
                       track: str | None = None, continuous: bool = False) -> Response:
        wav = _demo_file(segment, voice)
        if track is not None and wav.stem != track:
            raise HTTPException(409, "示范音已更新，请重新播放。")
        if continuous:
            return Response(continuous_wav(wav), media_type="audio/wav", headers={"Cache-Control": "no-store"})
        return FileResponse(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @lru_cache(maxsize=128)
    def _aligned_demo(wav: Path, text: str) -> list[dict]:
        return demo_word_timings(wav, text, providers.asr)

    @api.get("/api/articles/{article_id}/versions/{version_id}/sentences/{sentence_id}/demo")
    def sentence_demo(article_id: int, version_id: int, sentence_id: int, store: Store,
                      track: str | None = None, voice: DemoVoice = DEFAULT_DEMO_VOICE,
                      continuous: bool = False) -> Response:
        sentence = _get_sentence(get_article(article_id, store, version_id), sentence_id)
        return _demo_response(sentence, voice, track, continuous)

    @api.get("/api/articles/{article_id}/versions/{version_id}/retry-segments/{segment_id}/demo")
    def retry_segment_demo(article_id: int, version_id: int, segment_id: int, store: Store,
                           track: str | None = None, voice: DemoVoice = DEFAULT_DEMO_VOICE) -> FileResponse:
        segment = _get_retry_segment(get_article(article_id, store, version_id), segment_id)
        return _demo_response(segment, voice, track)

    def _demo_track(segment: dict, audio_path: str, voice: DemoVoice, timings: bool) -> dict:
        wav = _demo_file(segment, voice)
        audio_url = f"{audio_path}?track={wav.stem}"
        if voice != DEFAULT_DEMO_VOICE:
            audio_url += f"&voice={voice}"
        words = []
        if timings:
            try:
                words = _aligned_demo(wav, segment["text"])
            except (AsrUnavailable, RecordingError):
                pass
            except Exception:
                _LOGGER.exception("Could not align demonstration for %s", audio_path)
        return {"audio_url": audio_url, "words": words}

    @api.get("/api/articles/{article_id}/versions/{version_id}/sentences/{sentence_id}/demo-track")
    def sentence_demo_track(article_id: int, version_id: int, sentence_id: int, store: Store,
                            timings: bool = True, voice: DemoVoice = DEFAULT_DEMO_VOICE) -> dict:
        sentence = _get_sentence(get_article(article_id, store, version_id), sentence_id)
        url = api.url_path_for("sentence_demo", article_id=article_id, version_id=version_id, sentence_id=sentence_id)
        return _demo_track(sentence, url, voice, timings)

    @api.get("/api/articles/{article_id}/versions/{version_id}/retry-segments/{segment_id}/demo-track")
    def retry_segment_demo_track(article_id: int, version_id: int, segment_id: int, store: Store,
                                 timings: bool = True, voice: DemoVoice = DEFAULT_DEMO_VOICE) -> dict:
        segment = _get_retry_segment(get_article(article_id, store, version_id), segment_id)
        url = api.url_path_for("retry_segment_demo", article_id=article_id, version_id=version_id, segment_id=segment_id)
        return _demo_track(segment, url, voice, timings)

    # Fixed example vocabulary only. Use the same local voice and cache as word demonstrations.
    examples = frozenset("""
        bad bat bed bird boy buy caught cheap chip coat cot den fan fool full goat heat
        hot hut jeep jet late let light no now pat pleasure pressure red ride right seat
        sheep ship sin sing sip sum sun ten then thin van vest vine west wine yet zip
    """.split())

    @api.get("/api/phone-examples/{word}/demo")
    def example_demo(word: str, voice: DemoVoice = DEFAULT_DEMO_VOICE) -> FileResponse:
        if word not in examples:
            raise HTTPException(404, "没有这个音素例词。")
        return _demo_response({"id": word, "text": word}, voice)

    @api.get("/api/articles/{article_id}/versions/{version_id}/words/{word_id}/demo")
    def word_demo(article_id: int, version_id: int, word_id: int, store: Store,
                  voice: DemoVoice = DEFAULT_DEMO_VOICE) -> FileResponse:
        version = get_article(article_id, store, version_id)
        word = next((segment for segment in version["segments"]
                     if segment["id"] == word_id and segment["kind"] == "word"), None)
        if word is None:
            raise HTTPException(404, "找不到这个版本中的指定单词。")
        return _demo_response(word, voice)

    active_readings = {}

    @api.get("/api/reading-progress/{token}")
    async def reading_progress(token: str, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return {"stage": active_readings.get(token)}

    async def _save_reading(request: Request, store: Store, version: dict, file: FormUpload,
                            retry: SentenceRetry | None = None) -> dict:
        if version.get("deleted"):
            raise HTTPException(409, "请先恢复这篇文章，再继续录音。")
        token = request.headers.get("x-reading-token")
        if token and (len(token) != 36 or token in active_readings):
            raise HTTPException(409, "提交标识无效或已在使用。")

        def progress(stage):
            if token:
                active_readings[token] = stage

        progress("prepare")
        try:
            report = await run_in_threadpool(attempts.create, store, version, file.file, retry=retry, progress=progress)
        except ArticleDeleted as error:
            raise HTTPException(409, str(error)) from error
        except RecordingError as error:
            raise HTTPException(422, str(error)) from error
        except AsrUnavailable as error:
            raise HTTPException(503, str(error)) from error
        except ImportError as error:
            _LOGGER.exception("Could not load local ASR dependencies")
            raise HTTPException(503, "转写依赖无法加载。请在 SpeakAI 环境检查服务日志。") from error
        except Exception as error:
            _LOGGER.exception("Could not save reading for article %s version %s",
                              version["article_id"], version["version_id"])
            raise HTTPException(500, "处理录音失败。请查看本机服务日志后重试。") from error
        finally:
            if token:
                active_readings.pop(token, None)
        shadow = api.state.shadow
        if shadow is not None and report["scope"] != "selection":
            try:
                await run_in_threadpool(shadow.submit, attempts.audio_path(report["attempt_id"]), version["body"], report)
            except Exception:
                _LOGGER.exception("Could not queue shadow evaluation for attempt %s", report["attempt_id"])
        return report

    @api.post("/api/attempts", status_code=201)
    async def create_attempt(request: Request, store: Store,
                             first_kind: Literal["word", "segment", "paragraph"] | None = None,
                             first_id: int | None = None) -> dict:
        async with _attempt_form(request, "article_id", "version_id") as ((article_id, version_id), file):
            version = await run_in_threadpool(get_article, article_id, store, version_id)
            if first_kind is not None or first_id is not None:
                if first_kind == "segment":
                    target = _get_retry_segment(version, first_id)
                else:
                    target = next((s for s in version["segments"]
                                   if s["kind"] == first_kind and s["id"] == first_id), None)
                if not target:
                    raise HTTPException(422, "请重新选择此版本的首读范围。")
                version = version | {"first_target": target | {"kind": first_kind}}
            return await _save_reading(request, store, version, file)

    @lru_cache(maxsize=32)
    def _review_legacy(raw, modified):
        report = json.loads(raw)
        store = api.state.articles
        version = get_article(report["article_id"], store, report["version_id"])
        attempts.review_saved(report, version)
        return report

    def _read_report(raw, store, first=None):
        report = json.loads(raw)
        if ("anchor_review" not in report and report.get("asr", {}).get("engine") == "faster-whisper"
                and report.get("word_timings") and report.get("recognized_words")):
            try:
                modified = attempts.audio_path(report["attempt_id"]).stat().st_mtime_ns
            except OSError:
                return report
            report = _review_legacy(raw, modified)
            if report["scope"] == "sentence" and report.get("first_attempt_id"):
                if first is None:
                    parent = store.get_attempt(report["first_attempt_id"])
                    if parent and json.loads(parent).get("scope") in ("article", "selection"):
                        first = _read_report(parent, store)
                report = report | {"comparison": retry_comparison(first, report) if first else []}
        return report

    @api.get("/api/attempts/{attempt_id}")
    def reading_with_reviews(attempt_id: str, store: Store) -> dict:
        return store.with_reviews(get_attempt(attempt_id, store))

    @api.put("/api/attempts/{attempt_id}/findings/{finding_id}/misrecognition")
    def mark_misrecognition(attempt_id: str, finding_id: int, flag: Flag, store: Store):
        report = get_attempt(attempt_id, store)
        item = next((f for f in report.get("findings", []) if f.get("id") == finding_id), None)
        if not item or item.get("kind") not in {
                "suspected_omission", "suspected_substitution", "suspected_addition",
                "suspected_repetition", "alignment_review"}:
            raise HTTPException(404, "找不到这条转写提示。")
        store.mark_misrecognition(attempt_id, item, flag.selected)
        return flag

    def get_attempt(attempt_id: str, store: Store) -> dict:
        report = store.get_attempt(attempt_id)
        if report is None:
            raise HTTPException(404, "找不到这次朗读。")
        return _read_report(report, store)

    @api.get("/api/attempts/{attempt_id}/r003")
    @api.post("/api/attempts/{attempt_id}/r003")
    def acoustic_score(attempt_id: str, store: Store, request: Request, response: Response,
                       official: bool = False) -> dict:
        response.headers["Cache-Control"] = "no-store"
        report = get_attempt(attempt_id, store)
        version = get_article(report["article_id"], store, report["version_id"])
        try:
            return r003.assessment(local_directory.resolve(), attempts.audio_path(report["attempt_id"]).resolve(),
                                   report, version["body"], official if request.method == "POST" else None)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
            _LOGGER.warning("Local R003 assessment failed for attempt %s", report["attempt_id"])
            return {"status": "failed"}

    @api.get("/api/attempts/{attempt_id}/pronunciada")
    @api.post("/api/attempts/{attempt_id}/pronunciada")
    def pronunciada_reference(attempt_id: str, store: Store, request: Request, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        if not (manual_reference or reference_enabled):
            return {"status": "disabled"}
        report = get_attempt(attempt_id, store)
        version = get_article(report["article_id"], store, report["version_id"])
        if report["scope"] == "selection":
            return {"status": "disabled"}
        queue = api.state.learning
        path = queue.directory / f"{report['attempt_id']}.json"
        with reference_lock:
            try:
                receipt = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                receipt = None
            except (OSError, ValueError):
                _LOGGER.warning("Invalid Pronunciada receipt for attempt %s", attempt_id)
                receipt = {}
            result = public_assessment(report, version["body"], receipt)
            if manual_reference and result.get("reason") in ("no_receipt", "analysis_unavailable"):
                if request.method == "GET":
                    if receipt and isinstance(receipt.get("scoring"), dict):
                        codes = receipt["scoring"].get("issues")
                        if codes in (["unsupported_version"], ["weight_hash_mismatch"], ["ModuleNotFoundError"]):
                            result["reason"] = "invalid_cache"
                        elif codes in (["queue_full"], ["worker_timeout"]):
                            result["reason"] = codes[0]
                    return result | {"can_request": True}
                if not (shadow_cache / "models" / MODEL / "model.fp16.onnx").is_file():
                    return result | {"reason": "missing_cache", "can_request": True}
                audio = attempts.audio_path(report["attempt_id"])
                if not audio.is_file():
                    return result | {"reason": "missing_recording"}
                try:
                    queue.submit(audio, version["body"], report)
                except (OSError, RuntimeError):
                    _LOGGER.exception("Could not queue practice request")
                    return result | {"reason": "analysis_unavailable", "can_request": True}
                return {"status": "pending"}
            return result

    def _current_pronunciation(report: dict, result: dict) -> dict:
        scope = SHORT_SENTENCE_SCOPE if report.get("scope") == "sentence" else ARTICLE_SCORE_SCOPE
        pipeline, features = result.get("calibration_pipeline"), result.get("calibration_features")
        if result.get("score_scope") == scope and isinstance(pipeline, str) and isinstance(features, dict) and features:
            updated = result | {"scores": None, "score_status": "unavailable", "score_axis_reasons": {}}
            _pronunciation_analyzer()._apply_calibration(updated, scope, pipeline, features)
            return updated
        if result.get("scores") is not None:
            return result | {"scores": None, "score_scope": scope, "score_status": "unavailable",
                             "score_reason": "calibration_mismatch"}
        return result

    @api.get("/api/attempts/{attempt_id}/pronunciation")
    def saved_pronunciation(attempt_id: str, store: Store) -> dict:
        report = get_attempt(attempt_id, store)
        raw = store.get_pronunciation(attempt_id)
        if raw is None:
            return {"status": "not_analyzed", "phones": [], "scores": None}
        return _current_pronunciation(report, json.loads(raw))

    @api.post("/api/attempts/{attempt_id}/pronunciation")
    def analyze_pronunciation(attempt_id: str, store: Store) -> dict:
        report = get_attempt(attempt_id, store)
        article = get_article(report["article_id"], store, report["version_id"])
        audio = attempts.audio_path(attempt_id)
        if not audio.is_file():
            raise HTTPException(404, "本机录音文件已移走。")
        try:
            result = _pronunciation_analyzer().analyze(audio, report, article["body"])
            store.save_pronunciation(attempt_id, json.dumps(result, ensure_ascii=False, allow_nan=False))
        except Exception as error:
            _LOGGER.exception("Could not analyze acoustic evidence for attempt %s", attempt_id)
            raise HTTPException(503, "本机发音分析暂不可用，请参阅服务日志。") from error
        return result

    @api.get("/api/articles/{article_id}/history/compare")
    def compare_practice(article_id: int, store: Store,
                         baseline_id: Annotated[str, Query(min_length=1, max_length=128)],
                         candidate_id: Annotated[str, Query(min_length=1, max_length=128)]) -> dict:
        if baseline_id == candidate_id:
            raise HTTPException(422, "请选择两条不同的首读记录。")
        baseline = get_attempt(baseline_id, store)
        candidate = get_attempt(candidate_id, store)
        if baseline["article_id"] != article_id or candidate["article_id"] != article_id:
            raise HTTPException(404, "在这篇文章中找不到所选的朗读。")
        return compare_readings(baseline, candidate)

    def _get_first_attempt(attempt_id: str, store: Store) -> dict:
        report = get_attempt(attempt_id, store)
        if report["scope"] not in ("article", "selection"):
            raise HTTPException(409, "请从首读记录选择要重练的句子。")
        return report

    @api.post("/api/attempts/{attempt_id}/retries", status_code=201)
    async def create_retry(attempt_id: str, request: Request, store: Store, retry_segment_id: int | None = None) -> dict:
        first = await run_in_threadpool(_get_first_attempt, attempt_id, store)
        ids = ("sentence_id",) if retry_segment_id is None else ()
        async with _attempt_form(request, *ids) as (scope_ids, file):
            version = await run_in_threadpool(get_article, first["article_id"], store, first["version_id"])
            if retry_segment_id is None:
                retry = SentenceRetry(first, _get_sentence(version, scope_ids[0]))
            else:
                retry = SentenceRetry(first, _get_retry_segment(version, retry_segment_id), by_punctuation=True)
            if first["scope"] == "selection" and not (
                    retry.sentence["start"] < first["end_offset"] and first["start_offset"] < retry.sentence["end"]):
                raise HTTPException(422, "请选择与本次首读范围重叠的完整句或句段。")
            return await _save_reading(request, store, version, file, retry)

    @api.get("/api/attempts/{attempt_id}/retries")
    def list_retries(attempt_id: str, store: Store) -> list[dict]:
        first = _get_first_attempt(attempt_id, store)
        return [store.with_reviews(_read_report(report, store, first)) for report in store.list_retries(attempt_id)]

    @api.get("/api/attempts/{attempt_id}/audio")
    def attempt_audio(attempt_id: str, store: Store) -> FileResponse:
        get_attempt(attempt_id, store)
        path = attempts.audio_path(attempt_id)
        if not path.is_file():
            raise HTTPException(404, "本机录音文件已移走。")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    def _excerpt_audio(attempt_id: str, context: dict) -> Response:
        path = attempts.audio_path(attempt_id)
        if not path.is_file():
            raise HTTPException(404, "本机录音文件已移走。")
        if "start_sample" in context:
            clip = clip_recording_samples(path, context["start_sample"], context["end_sample"])
        else:
            clip = clip_recording(path, context["start_seconds"], context["end_seconds"])
        return Response(clip, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @api.get("/api/attempts/{attempt_id}/findings/{finding_id}/audio")
    def finding_audio(attempt_id: str, finding_id: int, store: Store) -> Response:
        report = get_attempt(attempt_id, store)
        finding = next((item for item in report["findings"] if item["id"] == finding_id), None)
        if finding is None or finding["context"] is None:
            raise HTTPException(404, "这条提示没有可回放的相邻录音。")
        return _excerpt_audio(attempt_id, finding["context"])

    @api.get("/api/attempts/{attempt_id}/phones/{phone_id}/audio")
    def phone_audio(attempt_id: str, phone_id: int, store: Store) -> Response:
        result = saved_pronunciation(attempt_id, store)
        phone = next((item for item in result["phones"] if item["id"] == phone_id), None)
        if phone is None or not phone.get("context"):
            raise HTTPException(404, "这个音素没有可回放的原声证据。")
        return _excerpt_audio(attempt_id, phone["context"])

    @api.get("/api/attempts/{attempt_id}/pauses/{pause_id}/audio")
    def pause_audio(attempt_id: str, pause_id: int, store: Store) -> Response:
        report = get_attempt(attempt_id, store)
        pauses = report.get("pause_analysis", {}).get("pauses", [])
        pause = next((item for item in pauses if item["id"] == pause_id), None)
        if pause is None:
            raise HTTPException(404, "找不到这处停顿回放。")
        return _excerpt_audio(attempt_id, pause["context"])

    @api.get("/api/attempts/{attempt_id}/words/{word_id}/audio")
    def word_audio(attempt_id: str, word_id: int, store: Store) -> Response:
        report = get_attempt(attempt_id, store)
        word = next((item for item in report.get("word_timings", []) if item["word_id"] == word_id), None)
        if word is None:
            raise HTTPException(404, "这个词没有可回放的时间位置。")
        return _excerpt_audio(attempt_id, word["context"])

    return api


_LOCAL_DIR = Path(os.environ.get("SPEAKAI_LOCAL_DIR") or _DEFAULT_LOCAL_DIR)
_DATABASE = Path(os.environ.get("SPEAKAI_DB_PATH") or (_LOCAL_DIR / "db/speakai.sqlite3"))
app = create_app(_DATABASE, local_directory=_LOCAL_DIR)
