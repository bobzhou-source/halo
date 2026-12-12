"""The shared CC-NEWS archive: a SQLite FTS5 index of news articles, each dated by its immutable crawl day.

Every read takes a cutoff day and returns only articles crawled strictly before it, so a question never sees a
page fetched on or after its due date. :mod:`forecasting.ccnews` writes the file in this schema.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

NEWS_ID_PREFIX = "N"
SCHEMA = (
    "CREATE TABLE docs (id INTEGER PRIMARY KEY, url TEXT NOT NULL, host TEXT NOT NULL, title TEXT NOT NULL, "
    "crawl_date TEXT NOT NULL, text TEXT NOT NULL)",
    "CREATE VIRTUAL TABLE docs_fts USING fts5(title, text, content='docs', content_rowid='id', "
    "tokenize='unicode61', detail='column')",
)
CRAWL_DATE_INDEX = "CREATE INDEX docs_crawl_date ON docs(crawl_date)"
# Each term's article count; fts5vocab counts by walking the term's whole posting list on every read.
TERMS_TABLE = (
    "CREATE TABLE terms (term TEXT PRIMARY KEY, docs INTEGER NOT NULL) WITHOUT ROWID",
    "CREATE VIRTUAL TABLE temp.docs_vocab USING fts5vocab(main, docs_fts, 'row')",
    "INSERT INTO terms SELECT term, doc FROM temp.docs_vocab",
    "DROP TABLE temp.docs_vocab",
)
# A search requires all of the rarest terms, then drops the commonest of them until enough articles match, and last
# takes any one term this rare. A term in more than 1/COMMON_TERM_SHARE of the archive narrows nothing and is used
# only when no rarer term exists.
MAX_QUERY_TERMS = 6
COMMON_TERM_SHARE = 10
MAX_SINGLE_TERM_DOCS = 1000
_TOKEN = re.compile(r"[a-z0-9]+")
# Row ids rise with the crawl day, so a day window is a row id range the full-text index walks newest first.
_NEWEST = "SELECT rowid FROM docs_fts WHERE docs_fts MATCH ? AND rowid < ? AND rowid >= ? ORDER BY rowid DESC LIMIT ?"
_FIRST_ID_FROM = "SELECT id FROM docs WHERE crawl_date >= ? ORDER BY crawl_date, id LIMIT 1"
_UNORDERED_IDS = (
    "SELECT count(*) FROM (SELECT id, lag(id) OVER (ORDER BY crawl_date, id) AS previous FROM docs) "
    "WHERE id < previous"
)


def query_terms(text: str, stopwords: frozenset[str]) -> list[str]:
    """Distinct lowercase alphanumeric tokens of ``text`` in order, without ``stopwords`` and one-letter tokens."""
    tokens = _TOKEN.findall(text.lower())
    return list(dict.fromkeys(token for token in tokens if len(token) > 1 and token not in stopwords))


def match_expression(terms: list[str]) -> str:
    """An FTS5 AND over quoted ``terms``, so no token is read as query syntax."""
    return " AND ".join(f'"{term}"' for term in terms)


class NewsArchive:
    """Read-only search over a CC-NEWS archive file, safe to share across threads."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"news archive {self.path} does not exist")
        self._local = threading.local()
        connection = self._connection()
        self.size = connection.execute("SELECT coalesce(max(id), 0) FROM docs").fetchone()[0]
        # Fails here, not mid-episode, on a Python whose SQLite lacks FTS5.
        connection.execute("SELECT rowid FROM docs_fts WHERE docs_fts MATCH 'a' LIMIT 0").fetchall()
        if connection.execute(_UNORDERED_IDS).fetchone()[0]:
            raise ValueError(f"news archive {self.path} does not number its articles in crawl-day order")

    def _connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(f"file:{self.path}?mode=ro&immutable=1", uri=True)
            self._local.connection = connection
        return connection

    def _query_terms(self, terms: list[str]) -> list[tuple[str, int]]:
        if not terms:
            return []
        marks = ",".join("?" * len(terms))
        counts = dict(self._connection().execute(f"SELECT term, docs FROM terms WHERE term IN ({marks})", terms))
        known = [term for term in terms if term in counts]
        ranked = sorted(known, key=lambda term: (counts[term], terms.index(term)))
        narrow = [term for term in ranked if counts[term] * COMMON_TERM_SHARE <= self.size] or ranked[:1]
        return [(term, counts[term]) for term in narrow[:MAX_QUERY_TERMS]]

    def search(
        self, terms: list[str], before: str, limit: int, *, since: str = "", newest: bool = False
    ) -> list[dict]:
        """Up to ``limit`` articles for ``terms`` crawled on or after the ISO day ``since`` and strictly before
        ``before``: those holding more of the rarest terms first, newest first among equals. ``newest`` orders by
        crawl day alone, over the articles holding at least the two rarest terms (one when nothing holds two).
        Each carries ``matched``, the terms it holds."""
        chosen = self._query_terms(terms)
        rare = [term for term, docs in chosen if docs <= MAX_SINGLE_TERM_DOCS]
        tiers = [(size, match_expression([term for term, _ in chosen[:size]])) for size in range(len(chosen), 1, -1)]
        single = [(1, " OR ".join(f'"{term}"' for term in rare))] if rare else []
        connection = self._connection()
        end, start = (
            (connection.execute(_FIRST_ID_FROM, (day,)).fetchone() or (self.size + 1,))[0] for day in (before, since)
        )
        found: dict[int, int] = {}
        for size, expression in tiers + single:
            if newest and size == 1 and found:
                break
            for (doc_id,) in connection.execute(_NEWEST, (expression, end, start, limit)):
                found.setdefault(doc_id, size)
            if len(found) >= limit and not newest:
                break
        top = (sorted(found.items(), reverse=True) if newest else list(found.items()))[:limit]
        if not top:
            return []
        marks = ",".join("?" * len(top))
        rows = {
            row[0]: row
            for row in self._connection().execute(
                f"SELECT id, url, title, crawl_date, text FROM docs WHERE id IN ({marks})", [doc for doc, _ in top]
            )
        }
        return [{**_article(rows[doc]), "matched": size} for doc, size in top]

    def open(self, doc_id: int, before: str) -> dict | None:
        """One article by row id, or ``None`` when it is unknown or was crawled on or after ``before``."""
        row = (
            self._connection()
            .execute(
                "SELECT id, url, title, crawl_date, text FROM docs WHERE id = ? AND crawl_date < ?", (doc_id, before)
            )
            .fetchone()
        )
        return None if row is None else _article(row)


def _article(row: tuple) -> dict:
    doc_id, url, title, crawl_date, text = row
    return {
        "doc_id": f"{NEWS_ID_PREFIX}{doc_id}",
        "url": url,
        "title": title,
        "published_date": crawl_date,
        "text": text,
    }
