"""Local HTTP interface for the SpeakAI article library and speech tools."""

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path, PureWindowsPath
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, field_validator

from .demo import DemoAudio, DemoUnavailable
from .storage import ArticleStore


_DEFAULT_LOCAL_DIR = Path(__file__).resolve().parents[1] / "local"
_LOGGER = logging.getLogger(__name__)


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


def create_app(database_path: Path, *, local_directory: Path = _DEFAULT_LOCAL_DIR) -> FastAPI:
    demo_audio = DemoAudio(local_directory / "models/tts/kokoro", local_directory / "audio/demo")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.articles = ArticleStore(database_path)
        yield

    api = FastAPI(title="SpeakAI", lifespan=lifespan, docs_url=None, redoc_url=None)

    @api.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.post("/api/imports")
    async def preview_txt(file: UploadFile) -> dict:
        filename = PureWindowsPath(file.filename or "").name
        if PureWindowsPath(filename).suffix.lower() != ".txt":
            raise HTTPException(415, "请上传 TXT 文件。")
        try:
            text = (await file.read()).decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise HTTPException(422, "请将 TXT 文件保存为 UTF-8 编码。") from error
        if not text.strip():
            raise HTTPException(422, "TXT 文件没有可导入的正文。")
        return {"filename": filename, "text": text}

    @api.post("/api/articles", status_code=201)
    def create_article(data: ArticleInput, store: Store) -> dict:
        return store.create(data.title, data.body)

    @api.post("/api/articles/{article_id}/versions", status_code=201)
    def save_version(article_id: int, data: ArticleInput, store: Store) -> dict:
        version = store.add_version(article_id, data.title, data.body)
        if version is None:
            raise HTTPException(404, "找不到这篇文章。")
        return version

    @api.get("/api/articles")
    def list_articles(store: Store) -> list[dict]:
        return store.list_articles()

    @api.get("/api/articles/{article_id}")
    def get_article(article_id: int, store: Store, version_id: int | None = None) -> dict:
        version = store.get(article_id, version_id)
        if version is None:
            raise HTTPException(404, "找不到这篇文章或指定的版本。")
        return version

    @api.get("/api/articles/{article_id}/versions/{version_id}/sentences/{sentence_id}/demo")
    def sentence_demo(article_id: int, version_id: int, sentence_id: int, store: Store) -> FileResponse:
        version = get_article(article_id, store, version_id)
        sentence = next(
            (segment for segment in version["segments"]
             if segment["id"] == sentence_id and segment["kind"] == "sentence"),
            None,
        )
        if sentence is None:
            raise HTTPException(404, "找不到这个版本中的指定句子。")
        try:
            wav = demo_audio.wav_for(sentence["text"])
        except DemoUnavailable as error:
            raise HTTPException(503, str(error)) from error
        except ImportError as error:
            _LOGGER.exception("The local TTS dependencies could not be loaded")
            raise HTTPException(503, "示范音依赖无法加载。请在 SpeakAI 环境检查服务日志。") from error
        except Exception as error:
            _LOGGER.exception("Could not synthesize demo for sentence %s", sentence_id)
            raise HTTPException(500, "生成示范音失败。请查看本机服务日志后重试。") from error
        return FileResponse(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    return api


_LOCAL_DIR = Path(os.environ.get("SPEAKAI_LOCAL_DIR") or _DEFAULT_LOCAL_DIR)
_DATABASE = Path(os.environ.get("SPEAKAI_DB_PATH") or (_LOCAL_DIR / "db/speakai.sqlite3"))
app = create_app(_DATABASE, local_directory=_LOCAL_DIR)
