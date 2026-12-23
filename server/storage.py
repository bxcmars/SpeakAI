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
CREATE TABLE IF NOT EXISTS deleted_articles (
    article_id INTEGER PRIMARY KEY REFERENCES articles(id)
);
CREATE TABLE IF NOT EXISTS purged_articles (
    article_id INTEGER PRIMARY KEY REFERENCES deleted_articles(article_id)
);
CREATE TABLE IF NOT EXISTS favorites (
    article_id INTEGER PRIMARY KEY REFERENCES articles(id),
    selected INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS practice_tasks (
    attempt_id TEXT NOT NULL REFERENCES attempts(id),
    segment_id INTEGER NOT NULL,
    focus INTEGER,
    skipped INTEGER,
    PRIMARY KEY (attempt_id, segment_id)
);
CREATE TABLE IF NOT EXISTS misrecognitions (
    attempt_id TEXT NOT NULL REFERENCES attempts(id),
    finding_id INTEGER NOT NULL,
    fingerprint TEXT NOT NULL,
    PRIMARY KEY(attempt_id, finding_id)
);
CREATE TABLE IF NOT EXISTS review_words (
    word TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'review' CHECK(status IN ('review','focus','mastered'))
);
CREATE TABLE IF NOT EXISTS mastery_daily (
    day TEXT PRIMARY KEY,
    gained INTEGER NOT NULL DEFAULT 0,
    removed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS pronunciation_reports (
    attempt_id TEXT PRIMARY KEY REFERENCES attempts(id),
    result TEXT NOT NULL
);
"""

_HISTORY_PAGE_SIZE = 20


class ArticleDeleted(ValueError):
    """A write targeted an article in the trash."""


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
            if db.execute("SELECT 1 FROM deleted_articles WHERE article_id = ?", (article_id,)).fetchone():
                raise ArticleDeleted("请先恢复这篇文章，再继续编辑或录音。")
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
            if not row:
                return None
            result = self._with_segments(db, row)
            if db.execute("SELECT 1 FROM deleted_articles WHERE article_id = ?", (article_id,)).fetchone():
                result["deleted"] = True
                if db.execute("SELECT 1 FROM purged_articles WHERE article_id=?", (article_id,)).fetchone():
                    result["purged"] = True
            return result

    def set_deleted(self, article_id: int, deleted: bool) -> bool:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM articles WHERE id = ?", (article_id,)).fetchone():
                return False
            if db.execute("SELECT 1 FROM purged_articles WHERE article_id=?", (article_id,)).fetchone():
                return False
            if deleted:
                db.execute("INSERT OR IGNORE INTO deleted_articles VALUES (?)", (article_id,))
            else:
                db.execute("DELETE FROM deleted_articles WHERE article_id = ?", (article_id,))
            return True

    @staticmethod
    def _discard_unused_versions(db):
        # Keep IDs reserved and preserve the original text needed by saved reports.
        unused = """SELECT id FROM article_versions WHERE article_id IN (SELECT article_id FROM purged_articles)
                    AND id NOT IN (SELECT version_id FROM attempts)"""
        db.execute(f"DELETE FROM segments WHERE version_id IN ({unused})")
        db.execute(f"DELETE FROM article_versions WHERE id IN ({unused})")

    def purge_articles(self, ids, *, all_deleted=False):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            trash = {r[0] for r in db.execute(
                "SELECT article_id FROM deleted_articles EXCEPT SELECT article_id FROM purged_articles")}
            if not ids or not set(ids).issubset(trash):
                return False
            if (all_deleted and set(ids) != trash) or (not all_deleted and len(ids) != 1):
                return False
            db.executemany("INSERT INTO purged_articles VALUES (?)", [(i,) for i in set(ids)])
            db.execute("DELETE FROM favorites WHERE article_id IN (SELECT article_id FROM purged_articles)")
            self._discard_unused_versions(db)
            return True

    def list_articles(self, deleted: bool = False, *, include_history=False) -> list[dict]:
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
                WHERE EXISTS (SELECT 1 FROM deleted_articles d WHERE d.article_id = v.article_id) = ?
                  AND (? OR v.article_id NOT IN (SELECT article_id FROM purged_articles))
                ORDER BY v.id DESC
                """, (deleted, include_history)
            )
            return [dict(row, deleted=True) if deleted else dict(row) for row in rows]

    def save_attempt(self, attempt_id: str, version_id: int, report: str,
                     *, first_attempt_id: str | None = None) -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            deleted = db.execute(
                "SELECT 1 FROM deleted_articles d JOIN article_versions v ON d.article_id = v.article_id WHERE v.id = ?",
                (version_id,),
            ).fetchone()
            if deleted:
                raise ArticleDeleted("请先恢复这篇文章，再继续录音。")
            db.execute("INSERT INTO attempts (id, version_id, report) VALUES (?, ?, ?)",
                       (attempt_id, version_id, report))
            if first_attempt_id is not None:
                db.execute("INSERT INTO attempt_retries (attempt_id, first_attempt_id) VALUES (?, ?)",
                           (attempt_id, first_attempt_id))

    @staticmethod
    def _finding_key(item):
        fields = ("kind", "basis", "start_offset", "end_offset", "expected", "spoken", "word_id")
        return sha256(repr(tuple(item.get(k) for k in fields)).encode()).hexdigest()

    def mark_misrecognition(self, attempt_id, item, selected):
        with closing(self._connect()) as db, db:
            if selected:
                db.execute("INSERT OR REPLACE INTO misrecognitions VALUES (?, ?, ?)",
                           (attempt_id, item["id"], self._finding_key(item)))
            else:
                db.execute("DELETE FROM misrecognitions WHERE attempt_id=? AND finding_id=?",
                           (attempt_id, item["id"]))

    def with_reviews(self, report, marks=None):
        attempt = report.get("attempt_id")
        if marks is None:
            with closing(self._connect()) as db:
                marks = {(attempt, r[0]): r[1] for r in db.execute(
                    "SELECT finding_id, fingerprint FROM misrecognitions WHERE attempt_id=?", (attempt,))}
        if not marks:
            return report
        # Never mutate the cached legacy report or the saved evidence.
        return report | {"findings": [
            item | {"user_disputed": True} if (attempt, item.get("id")) in marks
            and marks[(attempt, item["id"])] == self._finding_key(item) else item
            for item in report.get("findings") or []]}

    def favorites(self, legacy=(), update=None):
        with closing(self._connect()) as db, db:
            if legacy:
                db.executemany("""INSERT OR IGNORE INTO favorites SELECT id, 1 FROM articles WHERE id=?""",
                               [(key,) for key in legacy if 0 < key < 2**63])
            if update:
                db.execute("""INSERT INTO favorites VALUES (?,?)
                              ON CONFLICT(article_id) DO UPDATE SET selected=excluded.selected""", update)
            return [r[0] for r in db.execute("SELECT article_id FROM favorites WHERE selected=1")]

    def review_words(self, read_report):
        from .learning import overview
        with closing(self._connect()) as db, db:
            marks = {(row[0], row[1]): row[2] for row in db.execute(
                "SELECT attempt_id, finding_id, fingerprint FROM misrecognitions")}
            words, counts, changes, tasks = overview(db, lambda raw: self.with_reviews(read_report(raw, self), marks))
            states = dict(db.execute("SELECT word, status FROM review_words"))
            db.executemany("INSERT OR IGNORE INTO review_words(word) VALUES (?)",
                           [(w,) for w in words if w not in states])
            daily = [dict(row) for row in db.execute("SELECT * FROM mastery_daily ORDER BY day DESC")]
            return {"mastery_daily": daily, "tasks": tasks, "counts": counts, "changes": changes, "words": [
                {"word": word, "status": states.get(word, "review"), "examples": examples}
                for word, examples in sorted(words.items(), key=lambda pair: (-len(pair[1]), pair[0]))]}

    def set_word_status(self, word, status):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT status FROM review_words WHERE word=?", (word,)).fetchone()
            if previous is None:
                return 0
            gained = status == "mastered"
            if gained != (previous[0] == "mastered"):
                db.execute("INSERT INTO mastery_daily(day, gained, removed) VALUES (date('now','localtime'), ?, ?) "
                           "ON CONFLICT(day) DO UPDATE SET gained=gained+excluded.gained, "
                           "removed=removed+excluded.removed", (int(gained), int(not gained)))
            return db.execute("UPDATE review_words SET status=? WHERE word=?", (status, word)).rowcount

    def task_marks(self, attempt_id, segments, update=None, *, legacy=False):
        with closing(self._connect()) as db, db:
            if update:
                segment_id, field, value = update
                if field not in ("focus", "skipped"):
                    raise ValueError(field)
                # NULL means untouched. Never let another browser import over an explicit choice.
                condition = f" AND {field} IS NULL" if legacy else ""
                db.execute(f"UPDATE practice_tasks SET {field}=? WHERE attempt_id=? AND segment_id=?" + condition,
                           (value, attempt_id, segment_id))
            else:
                db.executemany("INSERT OR IGNORE INTO practice_tasks(attempt_id,segment_id) VALUES (?,?)",
                               [(attempt_id, segment_id) for segment_id in segments])
            return {r[0]: {"focus": bool(r[1]), "skipped": bool(r[2])} for r in db.execute(
                "SELECT segment_id,focus,skipped FROM practice_tasks WHERE attempt_id=?", (attempt_id,))}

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

    def first_reports(self, version_id: int) -> list[tuple[str, str | None]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """
                SELECT a.report, p.result FROM attempts a LEFT JOIN pronunciation_reports p ON p.attempt_id = a.id
                WHERE a.version_id = ? AND NOT EXISTS (SELECT 1 FROM attempt_retries WHERE attempt_id = a.id)
                ORDER BY a.rowid DESC
                """, (version_id,),
            )
            return [(row["report"], row["result"]) for row in rows]

    def get_pronunciation(self, attempt_id: str) -> str | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT result FROM pronunciation_reports WHERE attempt_id = ?", (attempt_id,)).fetchone()
            return row["result"] if row else None

    def save_pronunciation(self, attempt_id: str, result: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("""
                INSERT INTO pronunciation_reports VALUES (?, ?)
                ON CONFLICT (attempt_id) DO UPDATE SET result = excluded.result
                """, (attempt_id, result))

    def clear_history(self, expected_ids: list[str], *, target: str | None = None) -> str | None:
        from datetime import datetime

        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if target is None:
                ids = {r[0] for r in db.execute("SELECT id FROM attempts")}
            else:
                if not db.execute("SELECT 1 FROM attempts WHERE id=?", (target,)).fetchone():
                    return None
                ids = {target}
                ids.update(r[0] for r in db.execute(
                    "SELECT attempt_id FROM attempt_retries WHERE first_attempt_id=?", (target,)))
            if not ids or len(ids) != len(expected_ids) or ids != set(expected_ids):
                return None
            folder = self.path.parent / "backups"
            folder.mkdir(exist_ok=True)
            snapshot = folder / datetime.now().strftime("history-%Y%m%d-%H%M%S-%f.sqlite3")
            # A second reader snapshots committed data while the write lock blocks new attempts.
            with closing(self._connect()) as source, closing(sqlite3.connect(snapshot)) as backup:
                source.backup(backup)
                if backup.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise OSError("Invalid history backup")
            if target is None:
                for table in ("misrecognitions", "practice_tasks", "review_words", "mastery_daily",
                              "pronunciation_reports", "attempt_retries", "attempts"):
                    db.execute(f"DELETE FROM {table}")
            else:
                rows = [(key,) for key in ids]
                for table in ("misrecognitions", "practice_tasks", "pronunciation_reports", "attempt_retries"):
                    db.executemany(f"DELETE FROM {table} WHERE attempt_id=?", rows)
                db.executemany("DELETE FROM attempts WHERE id=?", rows)
            self._discard_unused_versions(db)
            return snapshot.name

    def learning_activity(self) -> list[dict]:
        """Calendar metadata only. Keep deleted readings in history but exclude them from resume."""
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT a.id AS attempt_id, v.article_id, v.id AS version_id, v.version, v.title,
                       d.article_id IS NOT NULL AS deleted, r.first_attempt_id,
                       json_extract(a.report, '$.created_at') AS created_at,
                       json_extract(a.report, '$.duration_seconds') AS duration_seconds,
                       json_extract(a.report, '$.retry_segment_id') AS segment_id,
                       json_extract(a.report, '$.sentence_id') AS sentence_id
                FROM attempts a JOIN article_versions v ON v.id = a.version_id
                LEFT JOIN deleted_articles d ON d.article_id = v.article_id
                LEFT JOIN attempt_retries r ON r.attempt_id = a.id
                ORDER BY a.rowid DESC
            """)
            return [dict(row) for row in rows]

    def list_first_readings(self, article_id: int, before: int | None, *, include_retries=False) -> dict | None:
        with closing(self._connect()) as db:
            if db.execute("SELECT 1 FROM articles WHERE id = ?", (article_id,)).fetchone() is None:
                return None
            rows = db.execute(
                """
                SELECT a.rowid AS cursor, a.id AS attempt_id, v.id AS version_id, v.version, v.title,
                       json_extract(a.report, '$.created_at') AS created_at,
                       json_extract(a.report, '$.duration_seconds') AS duration_seconds,
                       json_extract(a.report, '$.first_kind') AS first_kind,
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
            by_parent = {}
            if include_retries and rows:
                ids = [row["attempt_id"] for row in rows[:_HISTORY_PAGE_SIZE]]
                placeholders = ",".join("?" for _ in ids)
                for item in db.execute(f"""
                    SELECT r.first_attempt_id, a.id AS attempt_id,
                           json_extract(a.report, '$.created_at') AS created_at,
                           json_extract(a.report, '$.duration_seconds') AS duration_seconds,
                           json_extract(a.report, '$.sentence_text') AS sentence_text
                    FROM attempt_retries r JOIN attempts a ON a.id = r.attempt_id
                    JOIN attempts parent ON parent.id = r.first_attempt_id AND parent.version_id = a.version_id
                    WHERE r.first_attempt_id IN ({placeholders}) ORDER BY a.rowid DESC
                """, ids):
                    by_parent.setdefault(item["first_attempt_id"], []).append(dict(item))
        summaries = []
        for row in rows[:_HISTORY_PAGE_SIZE]:
            summary = dict(row)
            summary.pop("cursor")
            if summary["first_kind"] is None:
                summary.pop("first_kind")
            if include_retries:
                summary["retries"] = by_parent.get(summary["attempt_id"], [])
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
