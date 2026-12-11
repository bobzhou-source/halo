"""Per-question search archives for the tool-using forecaster, each doc dated strictly before its due date.

A doc needs a verified publication date before the due date, no modification date on or after it, and no
day or month on or after it in its URL, title or stored text (bare later years are refused in the URL and
title). Tavily and Firecrawl responses and direct page fetches are cached, so a rebuild spends nothing.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import html
import json
import logging
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from functools import partial
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv

from forecasting.data import DATA_ROOT, SPLITS_DIR, load_jsonl, write_jsonl
from forecasting.evidence import build_search_body, cache_path, dated_mentions, parse_published

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
ARCHIVE_DIR = DATA_ROOT / "search-v3"
CACHE_ROOT = DATA_ROOT / "raw" / "search-v3"
LEDGER_PATH = DATA_ROOT / "telemetry" / "search-v3.json"
SPLITS = ("fresh", "dev", "train")
EVAL_SPLITS = ("fresh", "dev")
TARGET_DOCS = 8
MIN_DOCS = 5
MAX_DOCS = 10
STORED_CHARS = 4800
MIN_TEXT_CHARS = 500
LOOKBACK_DAYS = 365
MAX_SCRAPES = 3
DEV_QUESTIONS = 200
TAVILY_CREDIT_CAP = 960
FIRECRAWL_CREDIT_CAP = 7000
# Live pages whose content tracks the outcome (markets, odds, encyclopedias, feeds) cannot be dated.
EXCLUDED_DOMAINS = frozenset(
    {
        "britannica.com",
        "facebook.com",
        "fandom.com",
        "instagram.com",
        "kalshi.com",
        "lines.com",
        "linkedin.com",
        "manifold.markets",
        "metaculus.com",
        "oddschecker.com",
        "polymarket.com",
        "predictit.org",
        "quora.com",
        "reddit.com",
        "stelq.com",
        "threads.com",
        "threads.net",
        "tiktok.com",
        "twitter.com",
        "wikipedia.org",
        "wikiwand.com",
        "x.com",
        "youtube.com",
    }
)

_MONTH_WORDS = frozenset(name.lower() for name in (*calendar.month_name[1:], *calendar.month_abbr[1:], "Sept"))
_QUESTION_LEAD = re.compile(r"^\s*(?:will|is|are|does|do|did|has|have|had|can|could|would|should|was|were)\s+", re.I)
_KEYWORD_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&.+-]*")
_KEYWORD_STOP = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "be", "been",
        "being", "will", "would", "could", "should", "can", "by", "with", "at", "as", "that", "this", "these",
        "those", "it", "its", "from", "before", "after", "than", "not", "no", "any", "more", "most", "least",
        "still", "officially", "end", "between", "during", "within", "next", "new", "about", "above", "below",
        "over", "under", "into", "out", "up", "down", "if", "whether", "which", "who", "what", "when", "where",
        "how", "there", "their", "his", "her", "he", "she", "they", "them", "we", "our", "you", "your", "i", "me",
        "my", "do", "does", "did", "has", "have", "had",
    }
)  # fmt: skip
_URL_YMD = re.compile(r"(?<!\d)(20\d{2})[/_.-](\d{1,2})[/_.-](\d{1,2})(?!\d)")
_URL_COMPACT = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)")
_URL_MDY = re.compile(r"(?<!\d)(\d{1,2})[/_.-](\d{1,2})[/_.-](20\d{2})(?!\d)")
_URL_YM = re.compile(r"(?<!\d)(20\d{2})[/_.-](\d{1,2})(?!\d)")
_URL_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_ISO_PREFIX = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_JSONLD_PUBLISHED = re.compile(r'"datePublished"\s*:\s*"([^"]+)"')
_JSONLD_MODIFIED = re.compile(r'"dateModified"\s*:\s*"([^"]+)"')
_CHARSET = re.compile(r"charset=([\w.-]+)", re.I)
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_BARE_URL = re.compile(r"https?://\S+")
_UPDATE_MARKER = re.compile(r"\b(?:updated|modified|edited|revised|corrected|published|posted)\b", re.I)
_TITLE_KEY = re.compile(r"[^a-z0-9]+")
_PUBLISHED_KEYS = frozenset(
    {
        "article:published_time",
        "article.published",
        "article_date_original",
        "citation_date",
        "citation_publication_date",
        "date",
        "datepublished",
        "dc.date",
        "dc.date.issued",
        "dcterms.created",
        "dcterms.issued",
        "og:published_time",
        "original-publish-date",
        "parsely-pub-date",
        "pubdate",
        "publish-date",
        "publish_date",
        "publishdate",
        "publication_date",
        "publishedtime",
        "sailthru.date",
    }
)
_MODIFIED_KEYS = frozenset(
    {
        "article:modified_time",
        "article.updated",
        "datemodified",
        "dc.date.modified",
        "dcterms.modified",
        "last-modified",
        "lastmod",
        "modifiedtime",
        "og:updated_time",
        "parsely-updated",
        "updated_time",
    }
)
_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}
_PAGE_TEXT_CHARS = 20000
_PAGE_BYTES = 3_000_000

Block = tuple[str, float, bool]


class ArchiveClient(Protocol):
    """The searches and fetches one archive build needs; every method returns None when it cannot answer."""

    def tavily(self, body: Mapping[str, Any]) -> dict[str, Any] | None: ...

    def firecrawl_search(self, body: Mapping[str, Any]) -> dict[str, Any] | None: ...

    def firecrawl_scrape(self, url: str) -> dict[str, Any] | None: ...

    def page(self, url: str) -> dict[str, Any]: ...

    def r2_payload(self, row: Mapping[str, Any]) -> dict[str, Any] | None: ...


def _day(year: str | int, month: str | int, day: str | int) -> date | None:
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


def keyword_query(question: str) -> str:
    """Up to ten content words of `question`, without its leading auxiliary verb, dates and filler."""
    words: list[str] = []
    seen: set[str] = set()
    for token in _KEYWORD_TOKEN.findall(_QUESTION_LEAD.sub("", question)):
        word = token.rstrip(".'")
        bare = word.lower()
        if not bare or bare in seen or bare in _KEYWORD_STOP or bare in _MONTH_WORDS:
            continue
        if re.fullmatch(r"[\d.,%$+-]+|\d{1,2}(?:st|nd|rd|th)", bare):
            continue
        seen.add(bare)
        words.append(word)
    return " ".join(words[:10])


def url_dates(url: str) -> tuple[list[date], list[date], list[int]]:
    """Days, months (as their first day) and bare years written in a URL's path and query."""
    parts = urlsplit(url)
    text = f"{parts.path}?{parts.query}"
    days = [found for match in _URL_YMD.finditer(text) if (found := _day(*match.groups()))]
    days += [found for match in _URL_COMPACT.finditer(text) if (found := _day(*match.groups()))]
    for match in _URL_MDY.finditer(text):
        # A numeric date is read both ways, so either reading can refuse it.
        first, second, year = match.groups()
        days += [found for found in (_day(year, first, second), _day(year, second, first)) if found]
    months = [found for match in _URL_YM.finditer(text) if (found := _day(match[1], match[2], 1))]
    years = [int(match[0]) for match in _URL_YEAR.finditer(text)]
    return days, months, years


def url_is_late(url: str, due: date) -> bool:
    """True when the URL writes a day or month on or after `due`, or a year after it."""
    days, months, years = url_dates(url)
    return any(found >= due for found in (*days, *months)) or any(year > due.year for year in years)


def label_is_late(text: str, due: date) -> bool:
    """True when `text` states a day or month on or after `due`, or a bare year after it."""
    return any(found.year > due.year if unit == "year" else found >= due for unit, found in dated_mentions(text))


def late_mentions(text: str, due: date) -> list[date]:
    """Days and months (from their first day) stated in `text` on or after `due`."""
    return [found for unit, found in dated_mentions(text) if unit != "year" and found >= due]


def parse_timestamp(value: object, retrieved_on: date) -> date | None:
    """Calendar date of a metadata timestamp; with a UTC offset, the later of its local and UTC dates."""
    text = html.unescape(" ".join(str(value or "").split()))
    if not text:
        return None
    stamp: datetime | None
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        try:
            stamp = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            stamp = None
    if stamp is not None:
        if stamp.tzinfo is None:
            return stamp.date()
        return max(stamp.date(), stamp.astimezone(UTC).date())
    prefix = _ISO_PREFIX.match(text)
    if prefix:
        return _day(*prefix.groups())
    return parse_published(text, retrieved_on)


class _PageText(HTMLParser):
    """Block text, title and metadata of one HTML page, skipping navigation and page chrome."""

    _SKIP = frozenset(
        {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "button", "select"}
        | {"iframe", "template", "figure"}
    )
    _BLOCKS = frozenset({"p", "h1", "h2", "h3", "h4", "li", "blockquote", "pre"})
    _HEADINGS = frozenset({"h1", "h2", "h3", "h4"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta: list[tuple[str, str]] = []
        self.blocks: list[Block] = []
        self._skip = 0
        self._in_title = False
        self._tag = ""
        self._parts: list[str] = []
        self._links = 0
        self._link_chars = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "meta":
            fields = {name.lower(): value or "" for name, value in attrs}
            key = fields.get("property") or fields.get("name") or fields.get("itemprop") or fields.get("http-equiv")
            if key and fields.get("content"):
                self.meta.append((key.lower(), fields["content"]))
        elif tag in self._SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self._BLOCKS:
            self._flush()
            self._tag = tag
        elif tag == "a":
            self._links += 1
        elif tag == "br":
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self._BLOCKS:
            self._flush()
        elif tag == "a":
            self._links = max(0, self._links - 1)

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif self._tag and not self._skip:
            self._parts.append(data)
            if self._links:
                self._link_chars += len(data.strip())

    def close(self) -> None:
        super().close()
        self._flush()

    def _flush(self) -> None:
        text = " ".join("".join(self._parts).split())
        if text:
            self.blocks.append((text, min(1.0, self._link_chars / len(text)), self._tag in self._HEADINGS))
        self._parts = []
        self._link_chars = 0
        self._tag = ""


def parse_page(markup: str, retrieved_on: date) -> dict[str, Any]:
    """Title, published and modified dates (ISO, from meta tags and JSON-LD) and capped block text of a page."""
    parser = _PageText()
    parser.feed(markup)
    parser.close()
    published = [value for key, value in parser.meta if key in _PUBLISHED_KEYS] + _JSONLD_PUBLISHED.findall(markup)
    modified = [value for key, value in parser.meta if key in _MODIFIED_KEYS] + _JSONLD_MODIFIED.findall(markup)
    blocks: list[Block] = []
    size = 0
    for block in parser.blocks:
        if size >= _PAGE_TEXT_CHARS:
            break
        blocks.append(block)
        size += len(block[0])
    return {
        "title": " ".join(parser.title.split()),
        "published": _iso_dates(published, retrieved_on),
        "modified": _iso_dates(modified, retrieved_on),
        "blocks": blocks,
    }


def _iso_dates(values: Iterable[object], retrieved_on: date) -> list[str]:
    return sorted({found.isoformat() for value in values if (found := parse_timestamp(value, retrieved_on))})


def markdown_blocks(markdown: str) -> list[Block]:
    """One block per markdown line: images and link targets removed, with the share of text that was link text."""
    blocks: list[Block] = []
    for line in markdown.splitlines():
        line = _MD_IMAGE.sub("", line)
        link_chars = sum(len(match[1].strip()) for match in _MD_LINK.finditer(line))
        line = _BARE_URL.sub("", _MD_LINK.sub(r"\1", line))
        heading = line.lstrip().startswith("#")
        text = " ".join(line.replace("**", "").replace("__", "").replace("|", " ").strip().lstrip("#>*+- ").split())
        if text and not set(text) <= set("-=_*:. "):
            blocks.append((text, min(1.0, link_chars / len(text)), heading))
    return blocks


def scraped_page(payload: Mapping[str, Any], retrieved_on: date) -> dict[str, Any]:
    """A Firecrawl scrape as a page: metadata dates and title, and its markdown as blocks."""
    data = payload.get("data") or {}
    metadata = {str(key).lower(): value for key, value in (data.get("metadata") or {}).items()}
    published: list[object] = []
    modified: list[object] = []
    for key, value in metadata.items():
        values = value if isinstance(value, list) else [value]
        if key in _PUBLISHED_KEYS:
            published.extend(values)
        elif key in _MODIFIED_KEYS:
            modified.extend(values)
    title = metadata.get("title") or metadata.get("og:title") or ""
    return {
        "title": " ".join(str(title[0] if isinstance(title, list) else title).split()),
        "published": _iso_dates(published, retrieved_on),
        "modified": _iso_dates(modified, retrieved_on),
        "blocks": markdown_blocks(str(data.get("markdown") or "")),
    }


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    window = text[:limit]
    for separator in ("\n", ". ", " "):
        cut = window.rfind(separator)
        if cut >= limit * 3 // 4 or (separator == " " and cut > 0):
            return window[: cut + (1 if separator == ". " else 0)].rstrip()
    return window


def compose_text(blocks: Sequence[Block], due: date) -> tuple[str | None, str]:
    """Stored text from page blocks with every block that dates itself on or after `due` removed.

    Refuses the page when such a block says it was updated or published, when those blocks are over a quarter
    of the page, or when too little text is left.
    """
    total = sum(len(text) for text, _, _ in blocks) or 1
    late_chars = 0
    kept: list[str] = []
    for text, link_share, heading in blocks:
        if late_mentions(text, due):
            if _UPDATE_MARKER.search(text):
                return None, "late_update"
            late_chars += len(text)
            continue
        if link_share <= 0.5 and (heading or len(text) >= 40):
            kept.append(text)
    if late_chars * 4 > total:
        return None, "late_share"
    body = _clip("\n".join(kept), STORED_CHARS)
    if len(body) < MIN_TEXT_CHARS:
        return None, "thin"
    # Joining blocks can form a new date across a line break ("in March\n2027").
    if late_mentions(body, due):
        return None, "late_join"
    return body, "ok"


def assess(
    candidate: Mapping[str, Any],
    page: Mapping[str, Any],
    due: date,
    scraped: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """The archive doc for one search candidate, or None and why it was refused.

    The publication date is the latest of the search, page-metadata and URL dates; text comes from the page,
    then the search's own markdown, then a scrape.
    """
    pages = [page] if scraped is None else [page, scraped]
    url = str(candidate["url"])
    dates: dict[str, str] = {}
    if candidate.get("date"):
        dates["search"] = str(candidate["date"])
    published = [value for item in pages for value in item.get("published", ())]
    if published:
        dates["meta"] = max(published)
    days, _, _ = url_dates(url)
    if days:
        dates["url"] = max(days).isoformat()
    if not dates:
        return None, "undated"
    if max(dates.values()) >= due.isoformat():
        return None, "late_published"
    modified = [value for item in pages for value in item.get("modified", ())]
    if modified and max(modified) >= due.isoformat():
        return None, "late_modified"
    title = str(candidate.get("title") or "") or next((str(item["title"]) for item in pages if item.get("title")), "")
    title = " ".join(title.split())[:180]
    if not title:
        return None, "untitled"
    if url_is_late(url, due) or label_is_late(title, due):
        return None, "late_label"
    sources: list[tuple[str, Sequence[Block]]] = [("page", page.get("blocks") or ())]
    if candidate.get("markdown"):
        sources.append((str(candidate["source"]), markdown_blocks(str(candidate["markdown"]))))
    if scraped is not None:
        sources.append(("scrape", scraped.get("blocks") or ()))
    refusal = "thin"
    for kind, blocks in sources:
        body, reason = compose_text(blocks, due)
        if body is not None:
            return {
                "title": title,
                "url": url,
                "published_date": max(dates.values()),
                "modified_date": max(modified) if modified else None,
                "date_sources": dates,
                "source": candidate["source"],
                "text_source": kind,
                "text": body,
            }, "ok"
        if reason != "thin":
            # A page that shows later dates is refused whatever its other text sources hold.
            return None, reason
        refusal = reason
    return None, refusal


def _host(url: str) -> str:
    host = urlsplit(url).netloc.lower().split("@")[-1].split(":")[0]
    return host.removeprefix("www.")


def _url_key(url: str) -> str:
    parts = urlsplit(url)
    return f"{_host(url)}{parts.path.rstrip('/')}?{parts.query}"


def _is_excluded(host: str, excluded: Iterable[str]) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in excluded)


def tavily_body(query: str, due: date) -> dict[str, Any]:
    """General Tavily search with raw markdown whose date window ends the day before `due`."""
    return {
        "query": query[:400],
        "topic": "general",
        "search_depth": "basic",
        "max_results": 20,
        "start_date": (due - timedelta(days=LOOKBACK_DAYS)).isoformat(),
        "end_date": (due - timedelta(days=1)).isoformat(),
        "include_raw_content": "markdown",
        "include_usage": True,
        "exclude_domains": sorted(EXCLUDED_DOMAINS),
    }


def firecrawl_body(query: str, due: date) -> dict[str, Any]:
    """Firecrawl news search whose custom date range ends the day before `due`."""
    start = due - timedelta(days=LOOKBACK_DAYS)
    end = due - timedelta(days=1)
    return {
        "query": query[:240],
        "limit": 10,
        "sources": ["news"],
        "tbs": f"cdr:1,cd_min:{start.month}/{start.day}/{start.year},cd_max:{end.month}/{end.day}/{end.year}",
    }


def _tavily_candidates(payload: Mapping[str, Any] | None, retrieved_on: date) -> list[dict[str, Any]]:
    candidates = []
    for item in (payload or {}).get("results") or []:
        found = parse_timestamp(item.get("published_date"), retrieved_on)
        candidates.append(
            {
                "url": str(item.get("url") or "").strip(),
                "title": " ".join(str(item.get("title") or "").split()),
                "date": found.isoformat() if found else None,
                "markdown": str(item.get("raw_content") or ""),
                "source": "tavily",
            }
        )
    return candidates


def _firecrawl_candidates(payload: Mapping[str, Any] | None, source: str, retrieved_on: date) -> list[dict[str, Any]]:
    data = (payload or {}).get("data")
    news = data.get("news") if isinstance(data, dict) else None
    candidates = []
    for item in news or []:
        found = parse_published(str(item.get("date") or ""), retrieved_on)
        candidates.append(
            {
                "url": str(item.get("url") or "").strip(),
                "title": " ".join(str(item.get("title") or "").split()),
                "date": found.isoformat() if found else None,
                "markdown": "",
                "source": source,
            }
        )
    return candidates


def _interleave(lists: Sequence[Sequence[dict[str, Any]]]) -> list[dict[str, Any]]:
    merged = []
    for rank in range(max((len(items) for items in lists), default=0)):
        merged.extend(items[rank] for items in lists if rank < len(items))
    return merged


def build_question(
    row: Mapping[str, Any],
    client: ArchiveClient,
    pool: Executor,
    *,
    eval_split: bool,
    retrieved_on: date,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Up to TARGET_DOCS archive docs for one question, in search rank order, and why each candidate was refused.

    An eval question assesses every candidate (a complete date audit), may scrape undated candidates, and runs
    a second query pair when it has fewer than MIN_DOCS docs.
    """
    due = date.fromisoformat(str(row["forecast_due_date"]))
    question = " ".join(str(row["question"]).split())
    keywords = keyword_query(question) or question
    excluded = EXCLUDED_DOMAINS | ({_host(str(row["market_url"]))} if row.get("market_url") else set())
    stats: Counter[str] = Counter()
    docs: list[dict[str, Any]] = []
    titles: set[str] = set()
    seen: set[str] = set()
    pending: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    scrapes = 0

    def accept(doc: dict[str, Any], source: str) -> None:
        key = _TITLE_KEY.sub(" ", doc["title"].lower()).strip()
        if key in titles:
            stats[f"{source}:duplicate_title"] += 1
        elif len(docs) < TARGET_DOCS:
            titles.add(key)
            docs.append(doc)

    rounds = [(question, keywords, True), (keywords, question, False)] if eval_split else [(question, keywords, True)]
    for tavily_query, firecrawl_query, first in rounds:
        if not first and len(docs) >= MIN_DOCS:
            break
        lists = [
            _tavily_candidates(client.tavily(tavily_body(tavily_query, due)), retrieved_on),
            _firecrawl_candidates(
                client.firecrawl_search(firecrawl_body(firecrawl_query, due)), "firecrawl", retrieved_on
            ),
        ]
        if first:
            lists.append(_firecrawl_candidates(client.r2_payload(row), "firecrawl", retrieved_on))
        candidates = []
        for candidate in _interleave(lists):
            key = _url_key(candidate["url"])
            if not candidate["url"].startswith("http") or key in seen:
                continue
            seen.add(key)
            if _is_excluded(_host(candidate["url"]), excluded) or urlsplit(candidate["url"]).path.lower().endswith(
                ".pdf"
            ):
                stats[f"{candidate['source']}:excluded"] += 1
                continue
            candidates.append(candidate)
        batch = max(1, len(candidates)) if eval_split else TARGET_DOCS
        for start in range(0, len(candidates), batch):
            if len(docs) >= TARGET_DOCS and not eval_split:
                break
            chunk = candidates[start : start + batch]
            for candidate, page in zip(chunk, pool.map(client.page, [item["url"] for item in chunk]), strict=True):
                doc, reason = assess(candidate, page, due)
                stats[f"{candidate['source']}:{reason}"] += 1
                if doc is not None:
                    accept(doc, candidate["source"])
                elif reason == "thin" or (reason == "undated" and eval_split):
                    pending.append((0 if reason == "thin" else 1, candidate, page))
        pending.sort(key=lambda item: item[0])
        while pending and len(docs) < TARGET_DOCS and scrapes < MAX_SCRAPES:
            _, candidate, page = pending.pop(0)
            payload = client.firecrawl_scrape(candidate["url"])
            if payload is None:
                continue
            scrapes += 1
            doc, reason = assess(candidate, page, due, scraped_page(payload, retrieved_on))
            stats[f"{candidate['source']}:scrape_{reason}"] += 1
            if doc is not None:
                accept(doc, candidate["source"])
    for index, doc in enumerate(docs, start=1):
        doc["doc_id"] = f"D{index}"
    return docs, stats


def audit_row(row: Mapping[str, Any]) -> list[str]:
    """Every way one archive row breaks its cutoff or the doc rules; empty when clean."""
    due = date.fromisoformat(str(row["forecast_due_date"]))
    docs = row.get("docs") or []
    problems = []
    if len(docs) > MAX_DOCS:
        problems.append(f"{row['id']}: {len(docs)} docs")
    if len({doc["doc_id"] for doc in docs}) != len(docs):
        problems.append(f"{row['id']}: duplicate doc ids")
    for doc in docs:
        tag = f"{row['id']}/{doc['doc_id']}"
        if date.fromisoformat(doc["published_date"]) >= due:
            problems.append(f"{tag}: published {doc['published_date']} on or after {due}")
        for name, value in (doc.get("date_sources") or {}).items():
            if date.fromisoformat(value) >= due:
                problems.append(f"{tag}: {name} date {value} on or after {due}")
        if doc.get("modified_date") and date.fromisoformat(doc["modified_date"]) >= due:
            problems.append(f"{tag}: modified {doc['modified_date']} on or after {due}")
        if url_is_late(doc["url"], due):
            problems.append(f"{tag}: URL dated on or after {due}")
        if label_is_late(doc["title"], due):
            problems.append(f"{tag}: title dated on or after {due}")
        late = late_mentions(doc["text"], due)
        if late:
            problems.append(f"{tag}: text mentions {late[0]}")
        if len(doc["text"]) > STORED_CHARS:
            problems.append(f"{tag}: text longer than {STORED_CHARS} characters")
    return problems


def assert_no_leak(rows: Iterable[Mapping[str, Any]]) -> None:
    """Raise ValueError naming every archive doc that shows a date on or after its question's due date."""
    problems = [problem for row in rows for problem in audit_row(row)]
    if problems:
        raise ValueError(f"{len(problems)} archive leak(s): " + "; ".join(problems[:20]))


def eval_floor() -> date:
    """The earliest forecast due date of any eval split; train questions must resolve before it."""
    return min(
        date.fromisoformat(str(row["forecast_due_date"]))
        for name in ("dev", "test", "fresh")
        for row in load_jsonl(SPLITS_DIR / f"{name}.jsonl")
    )


def _hash_key(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(str(row["id"]).encode()).hexdigest()


def select_rows(split: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Questions to archive: all of fresh, a fixed 200 of dev, and train resolved before every eval due date."""
    rows = load_jsonl(SPLITS_DIR / f"{split}.jsonl")
    if split == "dev":
        rows = sorted(rows, key=_hash_key)[:DEV_QUESTIONS]
    elif split == "train":
        floor = eval_floor().isoformat()
        eval_ids = {row["id"] for name in ("dev", "test", "fresh") for row in load_jsonl(SPLITS_DIR / f"{name}.jsonl")}
        rows = sorted(
            (row for row in rows if str(row["resolution_date"]) < floor and row["id"] not in eval_ids), key=_hash_key
        )
    return rows[:limit] if limit else rows


def audit_archives(archives: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Coverage per split; raises on any leak, a train question resolved on or after an eval due date, or a
    question in two splits."""
    for rows in archives.values():
        assert_no_leak(rows)
    floor = min(
        date.fromisoformat(str(row["forecast_due_date"])) for name in EVAL_SPLITS for row in archives.get(name, ())
    )
    late = [row["id"] for row in archives.get("train", ()) if date.fromisoformat(str(row["resolution_date"])) >= floor]
    if late:
        raise ValueError(f"{len(late)} train questions resolve on or after the first eval due date {floor}")
    owners: dict[str, str] = {}
    for name, rows in archives.items():
        for row in rows:
            if owners.setdefault(row["id"], name) != name:
                raise ValueError(f"question {row['id']} is in both {owners[row['id']]} and {name}")
    return {
        name: {
            "questions": len(rows),
            "with_min_docs": sum(len(row["docs"]) >= MIN_DOCS for row in rows),
            "coverage": sum(len(row["docs"]) >= MIN_DOCS for row in rows) / max(1, len(rows)),
            "docs": sum(len(row["docs"]) for row in rows),
            "doc_histogram": dict(sorted(Counter(len(row["docs"]) for row in rows).items())),
        }
        for name, rows in archives.items()
    }


class _Pace:
    """Spaces calls to one API across threads; a 429 holds every caller."""

    def __init__(self, per_minute: float) -> None:
        self._interval = 60 / per_minute
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._interval
        time.sleep(start - now)

    def hold(self, seconds: float) -> None:
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


def _digest(request: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class SearchClient:
    """Cached, paced Tavily and Firecrawl calls under cumulative credit caps, plus free direct page fetches."""

    def __init__(self, tavily_cap: int = TAVILY_CREDIT_CAP, firecrawl_cap: int = FIRECRAWL_CREDIT_CAP) -> None:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        self._keys = {
            "tavily": os.environ.get("TAVILY_API_KEY", ""),
            "firecrawl": os.environ.get("FIRECRAWL_API_KEY", ""),
        }
        missing = [name for name, key in self._keys.items() if not key]
        if missing:
            raise RuntimeError(f"set {', '.join(f'{name.upper()}_API_KEY' for name in missing)} in .env")
        self._caps = {"tavily": tavily_cap, "firecrawl": firecrawl_cap}
        self._lock = threading.Lock()
        self.spent: dict[str, int] = Counter(json.loads(LEDGER_PATH.read_text()) if LEDGER_PATH.is_file() else {})
        self.tavily_open = True
        self._paces = {"tavily": _Pace(60), "search": _Pace(20), "scrape": _Pace(40)}
        self._local = threading.local()
        self.retrieved_on = date.today()

    def tavily(self, body: Mapping[str, Any]) -> dict[str, Any] | None:
        def fetch() -> tuple[dict[str, Any] | None, bool]:
            if not self.tavily_open or not self._reserve("tavily", 1):
                return None, False
            response = self._post(TAVILY_URL, body, "tavily", self._paces["tavily"], attempts=5)
            if response is not None and response.status_code in (432, 433):
                self.tavily_open = False
                self._settle("tavily", 1, 0)
                logger.warning("Tavily plan limit reached (HTTP %s); continuing without Tavily", response.status_code)
                return None, False
            if response is None or response.status_code != 200:
                self._settle("tavily", 1, 1)
                logger.warning("Tavily search failed: %s", None if response is None else response.status_code)
                return None, False
            payload = response.json()
            self._settle("tavily", 1, int((payload.get("usage") or {}).get("credits", 1)), "tavily_calls")
            return payload, True

        return self._cached("tavily", body, fetch)

    def firecrawl_search(self, body: Mapping[str, Any]) -> dict[str, Any] | None:
        def fetch() -> tuple[dict[str, Any] | None, bool]:
            if not self._reserve("firecrawl", 2):
                return None, False
            response = self._post(FIRECRAWL_SEARCH_URL, body, "firecrawl", self._paces["search"], attempts=6)
            if response is None or response.status_code != 200:
                self._settle("firecrawl", 2, 0)
                logger.warning("Firecrawl search failed: %s", None if response is None else response.status_code)
                return None, False
            payload = response.json()
            self._settle("firecrawl", 2, int(payload.get("creditsUsed", 2)), "firecrawl_searches")
            return payload, True

        return self._cached("firecrawl-search", body, fetch)

    def firecrawl_scrape(self, url: str) -> dict[str, Any] | None:
        body = {"url": url, "formats": ["markdown"], "onlyMainContent": True, "parsers": []}

        def fetch() -> tuple[dict[str, Any] | None, bool]:
            if not self._reserve("firecrawl", 1):
                return None, False
            response = self._post(FIRECRAWL_SCRAPE_URL, body, "firecrawl", self._paces["scrape"], attempts=2)
            if response is None:
                self._settle("firecrawl", 1, 0)
                return None, False
            if response.status_code != 200:
                self._settle("firecrawl", 1, 0)
                return {"error": response.status_code}, True
            payload = response.json()
            data = payload.get("data") or {}
            credits = int((data.get("metadata") or {}).get("creditsUsed", 1))
            self._settle("firecrawl", 1, credits, "firecrawl_scrapes")
            data["markdown"] = str(data.get("markdown") or "")[:60000]
            return {"data": {"markdown": data["markdown"], "metadata": data.get("metadata") or {}}}, True

        payload = self._cached("firecrawl-scrape", body, fetch)
        return None if payload is None or "error" in payload else payload

    def page(self, url: str) -> dict[str, Any]:
        def fetch() -> tuple[dict[str, Any], bool]:
            try:
                with self._session().get(url, headers=_BROWSER_HEADERS, timeout=(4, 8), stream=True) as response:
                    kind = response.headers.get("content-type", "")
                    if response.status_code != 200 or "html" not in kind.lower():
                        return {"status": response.status_code}, True
                    chunks: list[bytes] = []
                    size = 0
                    deadline = time.monotonic() + 15
                    for chunk in response.iter_content(65536):
                        chunks.append(chunk)
                        size += len(chunk)
                        if size >= _PAGE_BYTES or time.monotonic() > deadline:
                            break
            except requests.RequestException as error:
                return {"status": type(error).__name__}, True
            charset = _CHARSET.search(kind)
            try:
                markup = b"".join(chunks).decode(charset[1] if charset else "utf-8", errors="replace")
            except LookupError:
                markup = b"".join(chunks).decode("utf-8", errors="replace")
            return {"status": 200, **parse_page(markup, self.retrieved_on)}, True

        return self._cached("page", {"url": url}, fetch) or {}

    def r2_payload(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        path = cache_path(build_search_body(str(row["question"]), str(row["forecast_due_date"])))
        return json.loads(path.read_text(encoding="utf-8"))["response"] if path.is_file() else None

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def _cached(
        self, kind: str, request: Mapping[str, Any], fetch: Callable[[], tuple[dict[str, Any] | None, bool]]
    ) -> dict[str, Any] | None:
        path = CACHE_ROOT / kind / f"{_digest(request)}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        response, cacheable = fetch()
        if cacheable:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {"request": request, "response": response, "retrieved_on": self.retrieved_on.isoformat()}
            temporary = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
            temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, path)
        return response

    def _reserve(self, service: str, amount: int) -> bool:
        with self._lock:
            if self.spent[service] + amount > self._caps[service]:
                return False
            self.spent[service] += amount
            self._persist()
            return True

    def _settle(self, service: str, reserved: int, actual: int, counter: str | None = None) -> None:
        with self._lock:
            self.spent[service] += actual - reserved
            if counter is not None:
                self.spent[counter] += 1
            self._persist()

    def _persist(self) -> None:
        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = LEDGER_PATH.with_name(f".{LEDGER_PATH.name}.tmp")
        temporary.write_text(json.dumps(dict(self.spent), sort_keys=True), encoding="utf-8")
        os.replace(temporary, LEDGER_PATH)

    def _post(
        self, url: str, body: Mapping[str, Any], service: str, pace: _Pace, attempts: int
    ) -> requests.Response | None:
        for attempt in range(attempts):
            pace.wait()
            try:
                response = self._session().post(
                    url, json=body, headers={"Authorization": f"Bearer {self._keys[service]}"}, timeout=(10, 90)
                )
            except requests.RequestException as error:
                logger.warning("%s: %s", url, type(error).__name__)
                time.sleep(5 * (attempt + 1))
                continue
            if response.status_code in (401, 402):
                raise RuntimeError(
                    f"{service} refused the request with HTTP {response.status_code}: {response.text[:200]}"
                )
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After", "")
                pace.hold(float(retry_after) if retry_after.isdigit() else 10 * (attempt + 1))
                continue
            return response
        return None


def build_split(split: str, client: ArchiveClient, workers: int, limit: int | None) -> dict[str, Any]:
    """Archive one split, write `search-v3/<split>.jsonl` after the leak audit, and return its build stats.

    Every eval question is written; a train question is written only with at least MIN_DOCS docs.
    """
    rows = select_rows(split, limit)
    eval_split = split in EVAL_SPLITS
    retrieved_on = date.today()
    stats: Counter[str] = Counter()
    archived: list[dict[str, Any] | None] = [None] * len(rows)
    started = time.monotonic()
    done = 0
    lock = threading.Lock()

    def one(pool: Executor, index: int) -> None:
        nonlocal done
        docs, counts = build_question(rows[index], client, pool, eval_split=eval_split, retrieved_on=retrieved_on)
        archived[index] = {**rows[index], "docs": docs}
        with lock:
            stats.update(counts)
            done += 1
            if done % 25 == 0 or done == len(rows):
                covered = sum(len(row["docs"]) >= MIN_DOCS for row in archived if row is not None)
                logger.info(
                    "%s %d/%d covered=%d spent=%s %.0fs",
                    split,
                    done,
                    len(rows),
                    covered,
                    dict(getattr(client, "spent", {})),
                    time.monotonic() - started,
                )

    with ThreadPoolExecutor(workers * 6) as pages, ThreadPoolExecutor(workers) as questions:
        list(questions.map(partial(one, pages), range(len(rows))))
    finished = [row for row in archived if row is not None]
    kept = finished if eval_split else [row for row in finished if len(row["docs"]) >= MIN_DOCS]
    assert_no_leak(kept)
    write_jsonl(ARCHIVE_DIR / f"{split}.jsonl", kept)
    summary = {
        "split": split,
        "attempted": len(rows),
        "written": len(kept),
        "with_min_docs": sum(len(row["docs"]) >= MIN_DOCS for row in finished),
        "doc_histogram": dict(sorted(Counter(len(row["docs"]) for row in finished).items())),
        "reasons": dict(sorted(stats.items())),
        "spent_total": dict(getattr(client, "spent", {})),
        "seconds": round(time.monotonic() - started),
    }
    (ARCHIVE_DIR / f"{split}.stats.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    """`build --split S` archives one split; `audit` re-checks every written archive across splits."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(prog="python -m forecasting.corpus")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--split", choices=SPLITS, required=True)
    build.add_argument("--limit", type=int)
    build.add_argument("--workers", type=int, default=12)
    build.add_argument("--tavily-cap", type=int, default=TAVILY_CREDIT_CAP)
    build.add_argument("--firecrawl-cap", type=int, default=FIRECRAWL_CREDIT_CAP)
    commands.add_parser("audit")
    args = parser.parse_args(argv)
    if args.command == "build":
        client = SearchClient(tavily_cap=args.tavily_cap, firecrawl_cap=args.firecrawl_cap)
        summary = build_split(args.split, client, args.workers, args.limit)
        logger.info("%s", json.dumps({key: value for key, value in summary.items() if key != "reasons"}, indent=2))
    else:
        archives = {
            name: load_jsonl(ARCHIVE_DIR / f"{name}.jsonl")
            for name in SPLITS
            if (ARCHIVE_DIR / f"{name}.jsonl").is_file()
        }
        logger.info("%s", json.dumps(audit_archives(archives), indent=2))


if __name__ == "__main__":
    main()
