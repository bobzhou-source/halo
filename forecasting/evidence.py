"""Date-gated Firecrawl evidence for a forecast, cached so a rerun spends nothing.

A result is kept only when its publication date is present, parseable, and strictly
before the forecast due date, and the title and snippet do not mention a later date.
Search uses a custom range that ends the day before the due date.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import signal
import threading
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
from dotenv import load_dotenv

from forecasting.data import (
    AUDIT_PATH,
    DATA_ROOT,
    SPLITS_DIR,
    TRAIN_RL_TARGET,
    load_jsonl,
    write_audit,
    write_jsonl,
    write_train_rl,
)

logger = logging.getLogger(__name__)

SEARCH_URL = "https://api.firecrawl.dev/v2/search"
CREDIT_URL = "https://api.firecrawl.dev/v2/team/credit-usage"
CACHE_DIR = DATA_ROOT / "raw" / "firecrawl"
TELEMETRY_PATH = DATA_ROOT / "telemetry" / "firecrawl.json"
LEDGER_PATH = TELEMETRY_PATH.with_name("firecrawl_ledger.json")
LOCK_PATH = TELEMETRY_PATH.with_suffix(".lock")
READY_PATH = SPLITS_DIR / "READY_evidence"
EVAL_READY_PATH = SPLITS_DIR / "READY_eval_evidence"
CREDIT_BUDGET = 7000
PROBE_CREDITS = 20
SEARCH_CREDITS = 2
MAX_KEPT = 3
SNIPPET_CHARS = 600
SEARCH_LIMIT = 5
SEARCHES_PER_MINUTE = 10
EVAL_SPLITS = ("test", "fresh", "dev")
SPLIT_PRIORITY = (*EVAL_SPLITS, "train")

_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_PATTERN = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})(?=\b|T\d{2}:)")
_DATED_URL_PATH = re.compile(r"\b(20\d{2})/(\d{1,2})/(\d{1,2})\b")
_MDY = re.compile(rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}}),?\s*(\d{{4}})\b", re.IGNORECASE)
_NUMERIC_MDY = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b")
_DMY = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_PATTERN})\.?\s+(\d{{4}})\b", re.IGNORECASE)
_MONTH_YEAR = re.compile(rf"\b({_MONTH_PATTERN})\.?\s+(\d{{4}})\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_ABSOLUTE = re.compile(
    rf"^(?:(\d{{4}})-(\d{{2}})-(\d{{2}})|({_MONTH_PATTERN})\.?\s+(\d{{1,2}}),\s*(\d{{4}})|(\d{{1,2}})\s+({_MONTH_PATTERN})\.?\s+(\d{{4}}))$",
    re.IGNORECASE,
)
_RELATIVE = re.compile(r"^(?:(\d+)|an?)\s+(hour|day|week|month|year)s?\s+ago$", re.IGNORECASE)


class FirecrawlAuthError(RuntimeError):
    """The Firecrawl key was rejected. Enrichment stops."""


def build_search_body(question: str, forecast_due_date: str) -> dict[str, Any]:
    """News search whose custom range ends the day before `forecast_due_date`."""
    due = date.fromisoformat(forecast_due_date)
    end = due - timedelta(days=1)
    start = date(2019, 1, 1)
    query = " ".join(question.split())[:240]
    return {
        "query": query,
        "limit": SEARCH_LIMIT,
        "sources": ["news"],
        "tbs": (f"cdr:1,cd_min:{start.month}/{start.day}/{start.year},cd_max:{end.month}/{end.day}/{end.year}"),
    }


def parse_published(value: str, retrieved_on: date) -> date | None:
    """Publication date from search metadata, or None if it is missing or not a real date.

    Relative metadata (`3 days ago`) is anchored on `retrieved_on`. A month is 28 days
    so the estimate is later than the calendar month and a borderline article is dropped
    rather than kept.
    """
    text = " ".join(str(value or "").split())
    if not text:
        return None
    if len(text) >= 10 and text[4] == "-" and _ISO_DATE.match(text):
        year, month, day = (int(part) for part in text[:10].split("-"))
        return _safe_date(year, month, day)
    absolute = _ABSOLUTE.fullmatch(text)
    if absolute:
        if absolute.group(1):
            return _safe_date(int(absolute.group(1)), int(absolute.group(2)), int(absolute.group(3)))
        if absolute.group(4):
            return _safe_date(
                int(absolute.group(6)), _MONTHS[absolute.group(4).lower().rstrip(".")], int(absolute.group(5))
            )
        return _safe_date(
            int(absolute.group(9)), _MONTHS[absolute.group(8).lower().rstrip(".")], int(absolute.group(7))
        )
    relative = _RELATIVE.fullmatch(text)
    if relative is None:
        return None
    count = 1 if relative.group(1) is None else int(relative.group(1))
    unit = relative.group(2).lower()
    if unit == "hour":
        return retrieved_on if count < 24 else retrieved_on - timedelta(days=count // 24)
    if unit == "day":
        return retrieved_on - timedelta(days=count)
    if unit == "week":
        return retrieved_on - timedelta(days=7 * count)
    if unit == "month":
        return retrieved_on - timedelta(days=28 * count)
    return retrieved_on - timedelta(days=365 * count)


def dated_mentions(text: str) -> Iterator[tuple[str, date]]:
    """Each date `text` states, as ("day", the date), ("month", its first day) or ("year", its January 1). A year
    inside a month-year mention is not yielded again."""
    for match in _ISO_DATE.finditer(text):
        found = _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if found is not None:
            yield "day", found
    for match in _MDY.finditer(text):
        found = _safe_date(int(match.group(3)), _MONTHS[match.group(1).lower().rstrip(".")], int(match.group(2)))
        if found is not None:
            yield "day", found
    for match in _DMY.finditer(text):
        found = _safe_date(int(match.group(3)), _MONTHS[match.group(2).lower().rstrip(".")], int(match.group(1)))
        if found is not None:
            yield "day", found
    for match in _NUMERIC_MDY.finditer(text):
        found = _safe_date(int(match.group(3)), int(match.group(1)), int(match.group(2)))
        if found is not None:
            yield "day", found
    consumed: set[tuple[int, int]] = set()
    for match in _MONTH_YEAR.finditer(text):
        consumed.add(match.span())
        found = _safe_date(int(match.group(2)), _MONTHS[match.group(1).lower().rstrip(".")], 1)
        if found is not None:
            yield "month", found
    for match in _YEAR.finditer(text):
        if not any(start <= match.start() < end for start, end in consumed):
            yield "year", date(int(match.group(0)), 1, 1)


def mentions_date_after(text: str, due: date) -> bool:
    """True when `text` states a calendar date, month, or year strictly after `due`."""
    # A named month is after the due date when it starts after `due`.
    return any(found.year > due.year if unit == "year" else found > due for unit, found in dated_mentions(text))


def select_evidence(
    payload: Mapping[str, Any], forecast_due_date: str, retrieved_on: date
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Keep up to three news rows with a verified date strictly before the due date.

    Drops a missing, unparseable, or late publication date, and a title or snippet
    that mentions a date after the due date. Rows without a verified date stay empty.
    """
    due = date.fromisoformat(forecast_due_date)
    stats = {"kept": 0, "dropped_date": 0, "dropped_leak": 0}
    data = payload.get("data")
    news = data.get("news") if isinstance(data, dict) else None
    if not isinstance(news, list):
        return [], stats
    kept: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in news:
        if not isinstance(item, dict):
            stats["dropped_date"] += 1
            continue
        published = parse_published(str(item.get("date") or ""), retrieved_on)
        url = str(item.get("url") or "").strip()
        title = " ".join(str(item.get("title") or "").split())
        if published is None or published >= due or not url or not title or url in seen_urls:
            stats["dropped_date"] += 1
            continue
        snippet = " ".join(str(item.get("snippet") or item.get("description") or "").split())
        dated_path = _DATED_URL_PATH.sub(lambda m: f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}", urlsplit(url).path)
        if mentions_date_after(f"{title}\n{snippet}\n{dated_path}", due):
            stats["dropped_leak"] += 1
            continue
        if len(snippet) > SNIPPET_CHARS:
            cut = snippet[:SNIPPET_CHARS].rsplit(" ", 1)[0]
            snippet = cut if len(cut) >= SNIPPET_CHARS // 2 else snippet[:SNIPPET_CHARS]
        seen_urls.add(url)
        kept.append(
            {
                "title": title[:180],
                "url": url,
                "published": published.isoformat(),
                "snippet": snippet,
            }
        )
        if len(kept) == MAX_KEPT:
            break
    stats["kept"] = len(kept)
    return kept, stats


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def cache_path(body: Mapping[str, Any]) -> Path:
    """Where the response to a search `body` is cached."""
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return CACHE_DIR / f"{digest}.json"


def _read_cache(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def _api_key() -> str:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if not key:
        raise FirecrawlAuthError("FIRECRAWL_API_KEY is not set")
    return key


def remaining_credits(session: requests.Session) -> int:
    """Credits still on the Firecrawl account."""
    response = session.get(CREDIT_URL, timeout=(10, 30))
    if response.status_code in (401, 403):
        raise FirecrawlAuthError(f"Firecrawl credit check returned HTTP {response.status_code}")
    response.raise_for_status()
    payload = response.json()
    return int(payload["data"]["remainingCredits"])


class _SnapshotReached(Exception):
    """The snapshot deadline doesn't allow another search."""


def _post_search(session: requests.Session, body: Mapping[str, Any], deadline: float) -> dict[str, Any]:
    # Only retry a rejection known not to have charged. Transport errors are ambiguous.
    for attempt in range(5):
        _pace_search(deadline)
        response = session.post(SEARCH_URL, json=body, timeout=(10, 70))
        if response.status_code in (401, 403):
            raise FirecrawlAuthError(f"Firecrawl search returned HTTP {response.status_code}")
        if response.status_code == 429 and attempt < 4:
            retry_after = response.headers.get("Retry-After", "")
            delay = float(retry_after) if retry_after.isdigit() else 60
            if time.time() + delay >= deadline:
                raise _SnapshotReached
            time.sleep(delay)
            continue
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("success") is not True:
            raise ValueError("Firecrawl search did not return a successful response")
        return payload
    raise AssertionError("retry loop must return or raise")


class _Budget:
    """Persist the worst-case charge before issuing each request."""

    def __init__(self, cap: int, used: int) -> None:
        self.cap = cap
        self.used = used
        self._lock = threading.Lock()

    def reserve(self) -> bool:
        with self._lock:
            if self.used + SEARCH_CREDITS > self.cap:
                return False
            self.used += SEARCH_CREDITS
            _write_json(LEDGER_PATH, {"credits_used": self.used})
            return True

    def settle(self, actual: int) -> None:
        with self._lock:
            self.used += actual - SEARCH_CREDITS
            _write_json(LEDGER_PATH, {"credits_used": self.used})
            if actual > SEARCH_CREDITS:
                self.cap = self.used
                raise RuntimeError(f"Firecrawl charged {actual} credits for a {SEARCH_CREDITS}-credit request")


def _priority(groups: dict[str, list[dict[str, Any]]]) -> list[tuple[str, list[int]]]:
    order = []
    for name in SPLIT_PRIORITY:
        if name not in groups:
            continue
        rows = groups[name]
        indices = list(range(len(rows)))
        if name == "train":
            indices.sort(key=lambda index: (rows[index]["forecast_due_date"], rows[index]["id"]), reverse=True)
        order.append((name, indices))
    return order


_THREAD = threading.local()
_PACING_LOCK = threading.Lock()
_next_search = 0.0


def _pace_search(deadline: float) -> None:
    global _next_search
    with _PACING_LOCK:
        now = time.monotonic()
        start = max(now, _next_search)
        delay = start - now
        if time.time() + delay >= deadline:
            raise _SnapshotReached
        _next_search = start + 60 / SEARCHES_PER_MINUTE + 0.1
    time.sleep(delay)
    if time.time() >= deadline:
        raise _SnapshotReached


def _worker_session(key: str) -> requests.Session:
    session = getattr(_THREAD, "session", None)
    if session is None:
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {key}"
        session.headers["Content-Type"] = "application/json"
        _THREAD.session = session
    return session


def _spent_already() -> int:
    if LEDGER_PATH.is_file():
        return int(json.loads(LEDGER_PATH.read_text(encoding="utf-8"))["credits_used"])
    recorded = (
        int(json.loads(TELEMETRY_PATH.read_text(encoding="utf-8"))["credits_used"]) if TELEMETRY_PATH.is_file() else 0
    )
    cached = sum(
        int(json.loads(path.read_text(encoding="utf-8"))["credits_used"]) for path in CACHE_DIR.glob("*.json")
    )
    return max(recorded, cached + PROBE_CREDITS)


def _on_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def enrich(
    splits: tuple[str, ...] = SPLIT_PRIORITY,
    cap: int = CREDIT_BUDGET,
    touch_ready: bool = True,
    stop_at: datetime | None = None,
) -> dict[str, Any]:
    """Search test, fresh, dev, then recent train under a cumulative cap and optional deadline."""
    if not 0 <= cap <= CREDIT_BUDGET:
        raise ValueError(f"cap must be from 0 to {CREDIT_BUDGET} credits")
    if stop_at is not None and stop_at.utcoffset() is None:
        raise ValueError("stop_at must include a timezone offset")
    deadline = stop_at.timestamp() if stop_at is not None else float("inf")
    signal.signal(signal.SIGTERM, _on_sigterm)
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if READY_PATH.is_file():
            raise RuntimeError("evidence is already frozen")
        return _enrich_locked(_api_key(), splits, cap, touch_ready, deadline)


def _enrich_locked(key: str, splits: tuple[str, ...], cap: int, touch_ready: bool, deadline: float) -> dict[str, Any]:
    remaining = remaining_credits(_worker_session(key))
    spent_already = _spent_already()
    budget = _Budget(min(cap, spent_already + remaining), spent_already)
    logger.info("firecrawl remaining=%s cumulative_cap=%s already=%s", remaining, budget.cap, spent_already)
    groups = {name: load_jsonl(SPLITS_DIR / f"{name}.jsonl") for name in splits}
    stats: Counter[str] = Counter()
    dirty: set[str] = set()
    stop = threading.Event()
    write_lock = threading.Lock()
    done = 0
    snapshot = threading.Event()

    def eval_complete() -> bool:
        return all(
            name in groups and all(row.get("evidence_attempted") for row in groups[name]) for name in EVAL_SPLITS
        )

    def report() -> dict[str, Any]:
        return _telemetry_document(stats, groups, remaining, budget.used)

    def checkpoint() -> None:
        for name in dirty:
            write_jsonl(SPLITS_DIR / f"{name}.jsonl", groups[name])
        if "train" in dirty:
            subset = write_train_rl(groups["train"])
            if AUDIT_PATH.is_file():
                audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
                audit["train_rl"] = subset
                write_audit(audit)
        dirty.clear()
        _write_json(TELEMETRY_PATH, report())

    def one(name: str, index: int) -> None:
        nonlocal done
        if stop.is_set():
            return
        row = groups[name][index]
        body = build_search_body(str(row["question"]), str(row["forecast_due_date"]))
        path = cache_path(body)
        cached = _read_cache(path)
        if cached is not None:
            payload = cached["response"]
            retrieved = date.fromisoformat(cached["retrieved_on"])
            with write_lock:
                stats["cache_hits"] += 1
        else:
            if not budget.reserve():
                with write_lock:
                    stats["stopped_for_budget"] += 1
                return
            try:
                payload = _post_search(_worker_session(key), body, deadline)
            except _SnapshotReached:
                budget.settle(0)
                snapshot.set()
                return
            except FirecrawlAuthError:
                budget.settle(0)
                stop.set()
                raise
            except requests.HTTPError as exc:
                if exc.response.status_code < 500:
                    budget.settle(0)
                with write_lock:
                    stats["errors"] += 1
                return
            except (requests.RequestException, ValueError):
                with write_lock:
                    stats["errors"] += 1
                return
            retrieved = datetime.now().astimezone().date()
            spent = int(payload["creditsUsed"])
            _write_json(
                path,
                {"retrieved_on": retrieved.isoformat(), "request": body, "response": payload, "credits_used": spent},
            )
            budget.settle(spent)
            with write_lock:
                stats["calls"] += 1
        evidence, gate = select_evidence(payload, str(row["forecast_due_date"]), retrieved)
        with write_lock:
            row["evidence"] = evidence
            row["evidence_attempted"] = True
            dirty.add(name)
            stats["results_kept"] += gate["kept"]
            stats["dropped_date"] += gate["dropped_date"]
            stats["dropped_leak"] += gate["dropped_leak"]
            if evidence:
                stats["items_enriched"] += 1
            done += 1
            if done % 25 == 0:
                checkpoint()
                logger.info(
                    "enriched %s credits=%s cache_hits=%s with_evidence=%s",
                    done,
                    budget.used,
                    stats["cache_hits"],
                    stats["items_enriched"],
                )

    with ThreadPoolExecutor(max_workers=SEARCHES_PER_MINUTE) as pool:
        train_processed = False
        try:
            for name, indices in _priority(groups):
                if name == "train" and set(EVAL_SPLITS) <= groups.keys() and not eval_complete():
                    break
                if name == "train" and deadline < float("inf"):
                    indices = indices[:TRAIN_RL_TARGET]
                # Only one small batch remains in flight at a time, including on SIGTERM.
                for offset in range(0, len(indices), SEARCHES_PER_MINUTE):
                    if snapshot.is_set() or time.time() >= deadline:
                        snapshot.set()
                        break
                    batch = indices[offset : offset + SEARCHES_PER_MINUTE]
                    list(pool.map(partial(one, name), batch))
                checkpoint()
                if name in EVAL_SPLITS and touch_ready and eval_complete() and not EVAL_READY_PATH.is_file():
                    _write_json(EVAL_READY_PATH, {"coverage": report()["coverage"]})
                    logger.info("eval evidence frozen")
                if name == "train":
                    train_processed = all(groups[name][index].get("evidence_attempted") for index in indices)
        finally:
            stop.set()
            pool.shutdown(wait=True, cancel_futures=True)
            checkpoint()
    result = report()
    train_complete = "train" in groups and (
        train_processed
        or snapshot.is_set()
        or (stats["stopped_for_budget"] and budget.used + SEARCH_CREDITS > budget.cap)
    )
    if touch_ready and eval_complete() and train_complete:
        _write_json(
            READY_PATH,
            {
                "credits_used": budget.used,
                "coverage": result["coverage"],
                "snapshot_deadline_reached": snapshot.is_set(),
            },
        )
    logger.info(
        "evidence done credits_used=%s enriched=%s eval_complete=%s final_train=%s",
        budget.used,
        result["items_enriched"],
        eval_complete(),
        train_complete,
    )
    return result


def _telemetry_document(
    stats: Counter[str],
    groups: dict[str, list[dict[str, Any]]],
    remaining_start: int,
    credits_used: int,
) -> dict[str, Any]:
    coverage = {
        name: {
            "rows": len(rows),
            "attempted": sum(bool(row.get("evidence_attempted")) for row in rows),
            "with_evidence": sum(bool(row.get("evidence")) for row in rows),
        }
        for name, rows in groups.items()
    }
    attempted = sum(item["attempted"] for item in coverage.values())
    enriched = sum(item["with_evidence"] for item in coverage.values())
    return {
        "calls": stats["calls"],
        "cache_hits": stats["cache_hits"],
        "credits_used": credits_used,
        "credits_remaining_start": remaining_start,
        "budget": CREDIT_BUDGET,
        "probe_credits_reserved": PROBE_CREDITS,
        "items_attempted": attempted,
        "items_enriched": enriched,
        "results_kept": stats["results_kept"],
        "dropped_missing_or_late_date": stats["dropped_date"],
        "dropped_leakage": stats["dropped_leak"],
        "stopped_for_budget": stats["stopped_for_budget"],
        "errors": stats["errors"],
        "hit_rate": (enriched / attempted) if attempted else 0.0,
        "coverage": coverage,
    }


def main(argv: list[str] | None = None) -> None:
    """`enrich` fills evidence from cached and live searches in split priority order."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m forecasting.evidence")
    subparsers = parser.add_subparsers(dest="command", required=True)
    enrich_parser = subparsers.add_parser("enrich")
    enrich_parser.add_argument("--splits", nargs="+", choices=SPLIT_PRIORITY, default=SPLIT_PRIORITY)
    enrich_parser.add_argument("--cap", type=int, default=CREDIT_BUDGET)
    enrich_parser.add_argument("--stop-at", type=datetime.fromisoformat)
    args = parser.parse_args(argv)
    if args.command == "enrich":
        enrich(splits=tuple(args.splits), cap=args.cap, stop_at=args.stop_at)


if __name__ == "__main__":
    main()
