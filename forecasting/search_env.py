"""``web_search`` and ``fetch_page`` over one forecasting question's pages and, optionally, the shared CC-NEWS
archive, with the parameters hosted search tools take (a query, a relevance or date sort, a recent-days window, a
result count).

A bad tool argument returns an error string; a bad archive raises. With a due date, no page dated on or after it is
searched or fetched.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from datetime import date, timedelta

from forecasting.news_archive import NEWS_ID_PREFIX, NewsArchive, query_terms

# A safety ceiling on tool-using turns; the prompts state no limit.
MAX_TOOL_TURNS = 20
SNIPPET_CHARS = 200
ARTICLE_CHARS = 2800
MAX_RESULTS = 8
DEFAULT_RESULTS = 5
SORTS = ("relevance", "date")
# Ten years: wider than any archive, and inside what a date can subtract.
MAX_DAYS_BACK = 3650

_BM25_K1 = 1.2
_BM25_B = 0.75
_CLIP_MARKER = "\n[\u2026 clipped]"
_DOC_FIELDS = ("doc_id", "title", "published_date", "text")

STOPWORDS = frozenset(
    {
        "a",
        "after",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "before",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "her",
        "his",
        "if",
        "in",
        "is",
        "it",
        "its",
        "no",
        "not",
        "of",
        "on",
        "or",
        "should",
        "than",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "whether",
        "which",
        "who",
        "whom",
        "will",
        "with",
        "would",
    }
)

_TOKEN = re.compile(r"[a-z0-9]+")
_TITLE_KEY = re.compile(r"[^a-z0-9]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Searches the web for pages published before the forecast date; returns each result's doc id, "
                "date, title, a short snippet and its URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search words.",
                    },
                    "sort": {
                        "type": "string",
                        "enum": list(SORTS),
                        "description": "relevance (default): best match first. date: newest first.",
                        "default": SORTS[0],
                    },
                    "days_back": {
                        "type": ["integer", "null"],
                        "description": "Only pages published in this many days before the forecast date.",
                        "default": None,
                        "minimum": 1,
                    },
                    "max_results": {
                        "type": "integer",
                        "description": f"How many results to return (default {DEFAULT_RESULTS}, at most {MAX_RESULTS}).",
                        "default": DEFAULT_RESULTS,
                        "minimum": 1,
                        "maximum": MAX_RESULTS,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Returns the text of one page (clipped to about 700 tokens).",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "Doc id returned by web_search.",
                    },
                },
                "required": ["doc_id"],
                "additionalProperties": False,
            },
        },
    },
]


def _tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in STOPWORDS]


def _coerce_max_results(max_results: object) -> int:
    try:
        parsed = int(max_results)
    except (TypeError, ValueError):
        return DEFAULT_RESULTS
    return min(max(parsed, 1), MAX_RESULTS)


def _normalize_doc_id(doc_id: str) -> str:
    text = doc_id.strip()
    if len(text) >= 2 and text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return text


def _snippet(text: str, query_tokens: list[str]) -> str:
    sentences = [part for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    start = 0
    distinct = set(query_tokens)
    if distinct and sentences:
        best_count = 0
        for index, sentence in enumerate(sentences):
            count = len(distinct.intersection(_tokenize(sentence)))
            if count > best_count:
                best_count = count
                start = index
    folded = " ".join(" ".join(sentences[start:]).split()) if sentences else " ".join(text.split())
    if len(folded) <= SNIPPET_CHARS:
        return folded
    window = folded[:SNIPPET_CHARS]
    space = window.rfind(" ")
    if space > 0:
        return window[:space] + "\u2026"
    return window + "\u2026"


def _normalize_article(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.split("\n"))


def _clip_article(text: str) -> str:
    normalized = _normalize_article(text)
    if len(normalized) <= ARTICLE_CHARS:
        return normalized
    window = normalized[:ARTICLE_CHARS]
    paragraph = window.rfind("\n")
    # Keep a paragraph break only when it falls in the last quarter of the window.
    if paragraph >= (len(window) * 3) // 4:
        return window[:paragraph] + _CLIP_MARKER
    sentence = window.rfind(". ")
    if sentence != -1:
        return window[: sentence + 1] + _CLIP_MARKER
    space = window.rfind(" ")
    if space > 0:
        return window[:space] + _CLIP_MARKER
    return window + _CLIP_MARKER


def _parse_arguments(arguments: object) -> dict | str:
    if arguments is None:
        return {}
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            loaded = json.loads(arguments)
        except json.JSONDecodeError:
            return "Error: malformed JSON arguments."
        if isinstance(loaded, dict):
            return loaded
        return "Error: arguments are not a JSON object."
    return "Error: arguments are not a JSON object."


def _required_text(arguments: dict, field: str) -> tuple[str | None, str | None]:
    if field not in arguments or arguments[field] is None:
        return None, f'Error: missing required argument "{field}".'
    value = arguments[field]
    if not isinstance(value, str):
        return None, f'Error: argument "{field}" must be a string.'
    if not value.strip():
        return None, f'Error: empty required argument "{field}".'
    return value, None


def build_archive(row: dict, news: NewsArchive | None) -> SearchArchive:
    """The tools' archive for one question: its own ``docs`` (none on rows without them) and ``news`` before its
    due date."""
    return SearchArchive(row.get("docs") or [], news, str(row["forecast_due_date"]))


def _title_key(title: str) -> str:
    return _TITLE_KEY.sub(" ", title.lower()).strip()


class SearchArchive:
    """BM25 index over one question's pages, merged with the shared news archive when ``news`` is given. With
    ``before``, the question's due date, only pages dated strictly before it are indexed or read."""

    def __init__(self, docs: list[dict], news: NewsArchive | None = None, before: str | None = None) -> None:
        """Index docs, leaving out any not dated before ``before``. Raise ValueError on a duplicate doc_id or a
        missing field, or on ``news`` without ``before``."""
        if news is not None and not before:
            raise ValueError("a news archive needs the question's due date as before")
        self._news = news
        self._before = before
        stored: list[dict] = []
        term_freqs: list[Counter[str]] = []
        lengths: list[int] = []
        by_id: dict[str, int] = {}
        for doc in docs:
            if not isinstance(doc, dict):
                raise ValueError("document must be a dict")
            for field in _DOC_FIELDS:
                if field not in doc:
                    raise ValueError(f"document missing {field}")
            doc_id = doc["doc_id"]
            if not isinstance(doc_id, str):
                raise ValueError("doc_id must be a string")
            if doc_id in by_id:
                raise ValueError(f"duplicate doc_id {doc_id!r}")
            title = doc["title"]
            published = doc["published_date"]
            text = doc["text"]
            for field, value in (("title", title), ("published_date", published), ("text", text)):
                if not isinstance(value, str):
                    raise ValueError(f"{field} must be a string")
            if before and not published < before:
                by_id[doc_id] = -1
                continue
            title_tokens = _tokenize(title)
            # A title token is stored twice so it outweighs one body hit of the same term.
            tokens = title_tokens + title_tokens + _tokenize(text)
            by_id[doc_id] = len(stored)
            stored.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "published_date": published,
                    "text": text,
                    "url": doc.get("url") or "",
                }
            )
            term_freqs.append(Counter(tokens))
            lengths.append(len(tokens))
        n_docs = len(stored)
        document_frequency: dict[str, int] = {}
        for tf in term_freqs:
            for term in tf:
                document_frequency[term] = document_frequency.get(term, 0) + 1
        # The added 1 keeps idf positive when a term is in every document.
        idf = {term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in document_frequency.items()}
        total_length = sum(lengths)
        self._docs = stored
        self._tf = term_freqs
        self._lengths = lengths
        self._idf = idf
        self._avgdl = total_length / n_docs if n_docs else 0.0
        self._by_id = {doc_id: index for doc_id, index in by_id.items() if index >= 0}

    def search(
        self,
        query: str,
        max_results: int = DEFAULT_RESULTS,
        *,
        sort: str = SORTS[0],
        days_back: int | None = None,
    ) -> list[dict]:
        """Return matching pages, each with a short snippet, a repeated URL or title dropped. ``relevance`` takes
        the question's own pages and the news archive's in turn, best first; ``date`` orders both newest first.
        ``days_back`` keeps pages dated in that many days before the due date, which the archive must then have."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if sort not in SORTS:
            raise ValueError(f"sort must be one of {SORTS}, got {sort!r}")
        since = ""
        if days_back is not None:
            if not self._before:
                raise ValueError("days_back needs the question's due date as before")
            since = (date.fromisoformat(self._before) - timedelta(days=days_back)).isoformat()
        limit = _coerce_max_results(max_results)
        newest = sort == "date"
        own = self._search_own(query, limit, since, newest)
        news = []
        if self._news is not None:
            news = self._news.search(query_terms(query, STOPWORDS), self._before, limit, since=since, newest=newest)
        if newest:
            # The sort is stable, so on one day the question's own pages stay ahead of the news archive's.
            candidates = sorted([*own, *news], key=lambda doc: doc["published_date"], reverse=True)
        else:
            candidates = [doc for pair in itertools.zip_longest(own, news) for doc in pair if doc is not None]
        merged: list[dict] = []
        seen: set[str] = set()
        for doc in candidates:
            keys = {_title_key(doc["title"])} | ({doc["url"]} if doc["url"] else set())
            if keys & seen:
                continue
            seen |= keys
            merged.append(_hit(doc, _tokenize(query)))
            if len(merged) == limit:
                break
        return merged

    def _search_own(self, query: str, limit: int, since: str, newest: bool) -> list[dict]:
        query_tokens = _tokenize(query)
        ranked: list[tuple[float, int]] = []
        if query_tokens:
            k1 = _BM25_K1
            b = _BM25_B
            avgdl = self._avgdl
            for index, tf in enumerate(self._tf):
                dl = self._lengths[index]
                ratio = (dl / avgdl) if avgdl else 1.0
                length_norm = k1 * (1.0 - b + b * ratio)
                score = 0.0
                for term in query_tokens:
                    freq = tf.get(term, 0)
                    if freq == 0:
                        continue
                    score += self._idf[term] * (freq * (k1 + 1.0)) / (freq + length_norm)
                if score > 0.0 and self._docs[index]["published_date"] >= since:
                    ranked.append((score, index))
            if newest:
                ranked.sort(key=lambda item: self._docs[item[1]]["published_date"], reverse=True)
            else:
                ranked.sort(key=lambda item: (-item[0], item[1]))
        return [self._docs[index] for _, index in ranked[:limit]]

    def open(self, doc_id: str) -> dict | None:
        """Return one clipped page, or None when the doc id is unknown (a page dated on or after the due date is
        unknown)."""
        if not isinstance(doc_id, str):
            raise TypeError("doc_id must be a string")
        normalized = _normalize_doc_id(doc_id)
        index = self._by_id.get(normalized)
        if index is not None:
            doc = self._docs[index]
        else:
            number = normalized.removeprefix(NEWS_ID_PREFIX)
            if self._news is None or not normalized.startswith(NEWS_ID_PREFIX) or not number.isdigit():
                return None
            doc = self._news.open(int(number), self._before)
            if doc is None:
                return None
        return {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "published_date": doc["published_date"],
            "text": _clip_article(doc["text"]),
        }


def _hit(doc: dict, query_tokens: list[str]) -> dict:
    return {
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "published_date": doc["published_date"],
        "url": doc["url"],
        "snippet": _snippet(doc["text"], query_tokens),
    }


def _format_search(query: str, hits: list[dict]) -> str:
    if not hits:
        return f'No page matched "{query}".'
    lines = []
    for hit in hits:
        line = f"[{hit['doc_id']}] {hit['published_date']} | {hit['title']} \u2014 {hit['snippet']}"
        lines.append(f"{line}\n   {hit['url']}" if hit["url"] else line)
    return "\n".join(lines)


def _format_article(article: dict) -> str:
    return f"[{article['doc_id']}] {article['title']}\nPublished: {article['published_date']}\n\n{article['text']}"


def _run_search(archive: SearchArchive, arguments: object) -> str:
    parsed = _parse_arguments(arguments)
    if isinstance(parsed, str):
        return parsed
    query, problem = _required_text(parsed, "query")
    if query is None:
        return problem or 'Error: missing required argument "query".'
    sort = parsed.get("sort") or SORTS[0]
    if sort not in SORTS:
        return f'Error: argument "sort" must be one of {", ".join(SORTS)}.'
    days_back = parsed.get("days_back")
    if days_back is not None and (isinstance(days_back, bool) or not isinstance(days_back, int) or days_back < 1):
        return 'Error: argument "days_back" must be a positive integer or null.'
    days_back = None if days_back is None else min(days_back, MAX_DAYS_BACK)
    hits = archive.search(query, parsed.get("max_results", DEFAULT_RESULTS), sort=sort, days_back=days_back)
    return _format_search(query, hits)


def _run_open(archive: SearchArchive, arguments: object) -> str:
    parsed = _parse_arguments(arguments)
    if isinstance(parsed, str):
        return parsed
    doc_id, problem = _required_text(parsed, "doc_id")
    if doc_id is None:
        return problem or 'Error: missing required argument "doc_id".'
    if not _normalize_doc_id(doc_id):
        return 'Error: empty required argument "doc_id".'
    article = archive.open(doc_id)
    if article is None:
        return f'Unknown doc_id "{_normalize_doc_id(doc_id)}". Use a doc_id returned by web_search.'
    return _format_article(article)


def run_tool(archive: SearchArchive, name: str, arguments: dict | str | None) -> str:
    """Return the tool message for one model call."""
    if name == "web_search":
        return _run_search(archive, arguments)
    if name == "fetch_page":
        return _run_open(archive, arguments)
    return f'Error: unknown tool "{name}".'
