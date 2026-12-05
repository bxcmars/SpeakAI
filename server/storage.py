"""SQLite storage for articles and immutable text versions."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from .text import article_segments, retry_segment_spans


_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS articles (
    id INTEGER PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS article_versions (
    id INTEGER PRIMARY KEY,
    article_id INTEGER NOT NULL REFERENCES articles(id),
    version INTEGER NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    body_sha256 TEXT NOT NULL,
    UNIQUE (article_id, version)
);
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    version_id INTEGER NOT NULL REFERENCES article_versions(id),
    kind TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS segments_by_version ON segments(version_id);
PRAGMA user_version = 1;
COMMIT;
"""

_ATTEMPTS = """
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY,
    version_id INTEGER NOT NULL REFERENCES article_versions(id),
    report TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempt_retries (
    attempt_id TEXT PRIMARY KEY REFERENCES attempts(id),
    first_attempt_id TEXT NOT NULL REFERENCES attempts(id)
);
CREATE INDEX IF NOT EXISTS attempts_by_version ON attempts(version_id);
CREATE INDEX IF NOT EXISTS retries_by_first_attempt ON attempt_retries(first_attempt_id);
"""

_HISTORY_PAGE_SIZE = 20


def _article_text(title: str, body: str) -> tuple[str, str]:
    title = title.strip()
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    if not title:
        raise ValueError("title is required")
    if not body.strip():
        raise ValueError("body is required")
    return title, body


class ArticleStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript(_SCHEMA)
            elif version != 1:
                raise RuntimeError(f"Unsupported article database schema version: {version}")
            # These tables are additive. Existing clients can still read their saved articles and attempts.
            db.executescript(_ATTEMPTS)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def create(self, title: str, body: str) -> dict:
        title, body = _article_text(title, body)
        with closing(self._connect()) as db, db:
            article_id = db.execute("INSERT INTO articles DEFAULT VALUES").lastrowid
            return self._insert_version(db, article_id, 1, title, body)

    def add_version(self, article_id: int, title: str, body: str) -> dict | None:
        title, body = _article_text(title, body)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            latest = db.execute(
                "SELECT MAX(version) FROM article_versions WHERE article_id = ?",
                (article_id,),
            ).fetchone()[0]
            if latest is None:
                return None
            return self._insert_version(db, article_id, latest + 1, title, body)

    def get(self, article_id: int, version_id: int | None = None) -> dict | None:
        with closing(self._connect()) as db:
            if version_id is None:
                row = db.execute(
                    "SELECT * FROM article_versions WHERE article_id = ? ORDER BY version DESC LIMIT 1",
                    (article_id,),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT * FROM article_versions WHERE article_id = ? AND id = ?",
                    (article_id, version_id),
                ).fetchone()
            return self._with_segments(db, row) if row else None

    def list_articles(self) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT v.article_id, v.id AS version_id, v.version, v.title
                FROM article_versions v
                JOIN (
                    SELECT article_id, MAX(version) AS version
                    FROM article_versions
                    GROUP BY article_id
                ) current ON v.article_id = current.article_id AND v.version = current.version
                ORDER BY v.id DESC
                """
            )
            return [dict(row) for row in rows]

    def save_attempt(self, attempt_id: str, version_id: int, report: str,
                     *, first_attempt_id: str | None = None) -> None:
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO attempts (id, version_id, report) VALUES (?, ?, ?)",
                       (attempt_id, version_id, report))
            if first_attempt_id is not None:
                db.execute("INSERT INTO attempt_retries (attempt_id, first_attempt_id) VALUES (?, ?)",
                           (attempt_id, first_attempt_id))

    def get_attempt(self, attempt_id: str) -> str | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT report FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
            return row["report"] if row else None

    def list_retries(self, first_attempt_id: str) -> list[str]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT attempts.report FROM attempts
                JOIN attempt_retries ON attempt_retries.attempt_id = attempts.id
                WHERE attempt_retries.first_attempt_id = ? ORDER BY attempts.rowid
                """,
                (first_attempt_id,),
            )
            return [row["report"] for row in rows]

    def list_first_readings(self, article_id: int, before: int | None) -> dict | None:
        with closing(self._connect()) as db:
            if db.execute("SELECT 1 FROM articles WHERE id = ?", (article_id,)).fetchone() is None:
                return None
            rows = db.execute(
                """
                SELECT a.rowid AS cursor, a.id AS attempt_id, v.id AS version_id, v.version, v.title,
                       json_extract(a.report, '$.created_at') AS created_at,
                       json_extract(a.report, '$.duration_seconds') AS duration_seconds,
                       (SELECT COUNT(*) FROM attempt_retries WHERE first_attempt_id = a.id) AS retry_count
                FROM article_versions v
                JOIN attempts a ON a.version_id = v.id
                WHERE v.article_id = ?
                  AND (? IS NULL OR a.rowid < ?)
                  AND NOT EXISTS (SELECT 1 FROM attempt_retries WHERE attempt_id = a.id)
                ORDER BY a.rowid DESC
                LIMIT ?
                """,
                (article_id, before, before, _HISTORY_PAGE_SIZE + 1),
            ).fetchall()
        summaries = []
        for row in rows[:_HISTORY_PAGE_SIZE]:
            summary = dict(row)
            summary.pop("cursor")
            summaries.append(summary)
        next_before = rows[_HISTORY_PAGE_SIZE - 1]["cursor"] if len(rows) > _HISTORY_PAGE_SIZE else None
        return {"attempts": summaries, "next_before": next_before}

    def _insert_version(
        self, db: sqlite3.Connection, article_id: int, version: int, title: str, body: str,
    ) -> dict:
        version_id = db.execute(
            """
            INSERT INTO article_versions (article_id, version, title, body, body_sha256)
            VALUES (?, ?, ?, ?, ?)
            """,
            (article_id, version, title, body, sha256(body.encode("utf-8")).hexdigest()),
        ).lastrowid
        db.executemany(
            "INSERT INTO segments (version_id, kind, start_offset, end_offset) VALUES (?, ?, ?, ?)",
            ((version_id, kind, start, end) for kind, start, end in article_segments(body)),
        )
        row = db.execute("SELECT * FROM article_versions WHERE id = ?", (version_id,)).fetchone()
        return self._with_segments(db, row)

    @staticmethod
    def _with_segments(db: sqlite3.Connection, row: sqlite3.Row) -> dict:
        article = dict(row)
        version_id = article.pop("id")
        article["version_id"] = version_id
        body = article["body"]
        spans = db.execute(
            "SELECT id, kind, start_offset, end_offset FROM segments WHERE version_id = ? ORDER BY id",
            (version_id,),
        )
        article["segments"] = [
            {"id": segment_id, "kind": kind, "start": start, "end": end, "text": body[start:end]}
            for segment_id, kind, start, end in spans
        ]
        article["retry_segments"] = [
            {"id": start, "start": start, "end": end, "text": body[start:end]}
            for start, end in retry_segment_spans(body)
        ]
        return article
