"""Local HTTP interface for the SpeakAI article library."""

from contextlib import asynccontextmanager
import os
from pathlib import Path, PureWindowsPath
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from pydantic import BaseModel, field_validator

from .storage import ArticleStore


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


def create_app(database_path: Path) -> FastAPI:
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

    return api


_DEFAULT_DATABASE = Path(__file__).resolve().parents[1] / "local" / "db" / "speakai.sqlite3"
app = create_app(Path(os.environ.get("SPEAKAI_DB_PATH") or _DEFAULT_DATABASE))
