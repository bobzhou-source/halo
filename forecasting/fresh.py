"""Deterministic fresh questions from the public Manifold Markets API.

`forecast_due_date` is seven days before the UTC resolution date, or the UTC
creation date when the market was created later than that, and is kept only when
it is strictly before the resolution date. A market created and resolved on the
same UTC day is dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shlex
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from forecasting.data import (
    DATA_ROOT,
    NEAR_DUPLICATE_THRESHOLD,
    SPLITS_DIR,
    jaccard,
    normalize_text,
    shingles,
    write_jsonl,
)

logger = logging.getLogger(__name__)

SEARCH_URL = "https://api.manifold.markets/v0/search-markets"
MARKET_URL = "https://api.manifold.markets/v0/market"
CACHE_DIR = DATA_ROOT / "raw" / "manifold"
COMMAND_PATH = DATA_ROOT / "audit" / "fresh_command.txt"
SELECTION_PATH = DATA_ROOT / "audit" / "fresh_selection.json"
LEAD_DAYS = 7
MIN_WORDS = 6
# Strictest floor that still yields at least `minimum` markets wins.
QUALITY_FLOORS = ((30, 1000.0), (20, 500.0), (15, 200.0))
TERMS = (
    "election",
    "trump",
    "congress",
    "senate",
    "bitcoin",
    "openai",
    "china",
    "israel",
    "ukraine",
    "fed",
    "nfl",
    "oscar",
    "president",
    "war",
    "ai",
    "price",
)
_REJECT = re.compile(
    r"(?i)(\bwill i\b|\bam i\b|\bdo i\b|\bhave i\b|\bmy\b|\bi'm\b|"
    r"\bthis market\b|\bthis question\b|\bthis story\b|\bmanifold\b|\bcoinflip\b|"
    r"\bhomework\b|\bdiscussion post\b)"
)
_MONTH_NUMBERS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_MONTH_PATTERN = "|".join(sorted(_MONTH_NUMBERS, key=len, reverse=True))
_EXPLICIT_MDY = re.compile(rf"(?i)\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d{{2}})\b")
_EXPLICIT_DMY = re.compile(rf"(?i)\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_PATTERN})\.?\s+(20\d{{2}})\b")
_MONTH_YEAR = re.compile(rf"(?i)\b({_MONTH_PATTERN})\.?\s+(20\d{{2}})\b")
_YEARLESS_MD = re.compile(rf"(?i)\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*,?\s*20\d{{2}})")
_BEFORE_YEAR = re.compile(r"(?i)\b(?:before|prior to)\s+(20\d{2})\b")
_END_OF_YEAR = re.compile(r"(?i)\b(?:end\s+of|eoy|in|during|by)\s+(?:the\s+)?(?:end\s+(?:of\s+)?)?(20\d{2})\b")
_REVISION_DATE = re.compile(
    rf"(?i)\b(?:update|clarification|edit)\s*[:(]?\s*(20\d{{2}}-\d{{2}}-\d{{2}}|"
    rf"(?:{_MONTH_PATTERN})\.?\s+\d{{1,2}},?\s+20\d{{2}}|\d{{1,2}}\s+(?:{_MONTH_PATTERN})\.?\s+20\d{{2}})\b"
)
_RESOLVED_UPDATE = re.compile(
    r"(?i)\b(?:(?:the creator is |(?:the|this) market (?:has been |was |is being ))"
    r"resolv(?:ed|ing) (?:the market )?(?:to |as )?[\"']?(?:yes|no))\b"
)


def _month_end(year: int, month: int) -> date:
    if month == 12:
        return date(year, 12, 31)
    return date(year, month + 1, 1) - timedelta(days=1)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def stated_event_dates(question: str, resolved: date) -> list[date]:
    """Dates by which the question text says the outcome is determined.

    A yearless month-day is pinned to the resolution year when that day is not
    after the resolution. "before 2026" means the event is over on 2025-12-31.
    "in 2026" and "by 2026" mean 2026-12-31.
    """
    found: list[date] = []
    for match in _EXPLICIT_MDY.finditer(question):
        parsed = _safe_date(int(match.group(3)), _MONTH_NUMBERS[match.group(1).lower()], int(match.group(2)))
        if parsed is not None:
            found.append(parsed)
    for match in _EXPLICIT_DMY.finditer(question):
        parsed = _safe_date(int(match.group(3)), _MONTH_NUMBERS[match.group(2).lower()], int(match.group(1)))
        if parsed is not None:
            found.append(parsed)
    for match in _MONTH_YEAR.finditer(question):
        found.append(_month_end(int(match.group(2)), _MONTH_NUMBERS[match.group(1).lower()]))
    for match in _YEARLESS_MD.finditer(question):
        parsed = _safe_date(resolved.year, _MONTH_NUMBERS[match.group(1).lower()], int(match.group(2)))
        if parsed is not None and parsed <= resolved:
            found.append(parsed)
    for match in _BEFORE_YEAR.finditer(question):
        found.append(date(int(match.group(1)) - 1, 12, 31))
    for match in _END_OF_YEAR.finditer(question):
        found.append(date(int(match.group(1)), 12, 31))
    return found


def horizon_reject_reason(question: str, due: date, resolved: date, resolution: str) -> str | None:
    """Drop a question already decided before the due date, or a NO closed before its year.

    An early YES can be a real resolution. A NO in an earlier year than the stated
    deadline closed before the outcome existed.
    """
    dates = stated_event_dates(question, resolved)
    if not dates:
        return None
    latest = max(dates)
    if latest < due:
        return "stale_horizon"
    if resolution == "NO" and latest.year > resolved.year:
        return "early_close"
    return None


def forecast_due_date(created_ms: int, resolution_ms: int, lead_days: int = LEAD_DAYS) -> str | None:
    """UTC due date `lead_days` before resolution, not earlier than creation.

    Returns None when that date is not strictly before the resolution date.
    """
    created = datetime.fromtimestamp(created_ms / 1000, UTC).date()
    resolved = datetime.fromtimestamp(resolution_ms / 1000, UTC).date()
    due = resolved - timedelta(days=lead_days)
    if due < created:
        due = created
    if due >= resolved:
        return None
    return due.isoformat()


def plain_text(value: Any) -> str:
    """Flatten a Manifold string or TipTap document to plain text."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := plain_text(item)))
    if isinstance(value, dict):
        parts: list[str] = []
        if isinstance(value.get("text"), str):
            parts.append(value["text"])
        if "content" in value:
            nested = plain_text(value["content"])
            if nested:
                parts.append(nested)
        return "\n".join(parts)
    return ""


def reject_reason(
    market: dict[str, Any],
    start: date,
    end: date,
    min_bettors: int,
    min_volume: float,
) -> str | None:
    """Why a raw market is unusable, or None when it passes the quality gate."""
    if market.get("outcomeType") != "BINARY":
        return "not_binary"
    if market.get("resolution") not in ("YES", "NO"):
        return "not_yes_no"
    if not market.get("isResolved"):
        return "unresolved"
    question = " ".join(str(market.get("question") or "").split())
    if _REJECT.search(question):
        return "personal_or_meta"
    if len(question.split()) < MIN_WORDS:
        return "too_short"
    bettors = market.get("uniqueBettorCount") or 0
    volume = market.get("volume") or 0
    if bettors < min_bettors:
        return "few_bettors"
    if volume < min_volume:
        return "low_volume"
    resolution_ms = market.get("resolutionTime")
    created_ms = market.get("createdTime")
    if not isinstance(resolution_ms, (int, float)) or not isinstance(created_ms, (int, float)):
        return "missing_time"
    resolved = datetime.fromtimestamp(resolution_ms / 1000, UTC).date()
    if not start <= resolved <= end:
        return "outside_window"
    due_text = forecast_due_date(int(created_ms), int(resolution_ms))
    if due_text is None:
        return "no_forecast_day"
    return horizon_reject_reason(question, date.fromisoformat(due_text), resolved, str(market.get("resolution")))


def collapse_near_duplicates(rows: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    """Keep the highest-bettor row in each near-duplicate cluster."""
    kept: list[dict[str, Any]] = []
    kept_grams: list[frozenset[int]] = []
    ordered = sorted(rows, key=lambda row: (row["unique_bettors"], row["volume"], row["id"]), reverse=True)
    for row in ordered:
        grams = shingles(normalize_text(row["question"]))
        if any(jaccard(grams, previous) >= threshold for previous in kept_grams):
            continue
        kept.append(row)
        kept_grams.append(grams)
    return kept


def choose_ids(ids: list[str], max_items: int, seed: int) -> list[str]:
    """Deterministic subset: sha256(seed:id) order, independent of Python's RNG."""
    ranked = sorted(ids, key=lambda item: hashlib.sha256(f"{seed}:{item}".encode()).hexdigest())
    return ranked[:max_items]


def conflicts(question: str, protected: list[dict[str, Any]], threshold: float) -> bool:
    """True when `question` exactly or nearly duplicates a protected question."""
    norm = normalize_text(question)
    grams = shingles(norm)
    return any(other["norm"] == norm or jaccard(grams, other["shingles"]) >= threshold for other in protected)


def select_markets(
    markets: list[dict[str, Any]],
    start: date,
    end: date,
    max_items: int,
    seed: int,
    protected_questions: list[str],
    minimum: int = 150,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Quality-filter, collapse near-duplicates, drop dev/test conflicts, then hash-sample."""
    by_id: dict[str, dict[str, Any]] = {}
    for market in markets:
        market_id = str(market.get("id") or "")
        if market_id:
            by_id.setdefault(market_id, market)
    unique = list(by_id.values())
    chosen_floor = QUALITY_FLOORS[-1]
    passing: list[dict[str, Any]] = []
    for min_bettors, min_volume in QUALITY_FLOORS:
        passing = [market for market in unique if reject_reason(market, start, end, min_bettors, min_volume) is None]
        chosen_floor = (min_bettors, min_volume)
        if len(passing) >= minimum:
            break
    rows = [_candidate(market) for market in passing]
    collapsed = collapse_near_duplicates(rows, NEAR_DUPLICATE_THRESHOLD)
    protected = [
        {"norm": normalize_text(question), "shingles": shingles(normalize_text(question))}
        for question in protected_questions
        if question.strip()
    ]
    disjoint = [row for row in collapsed if not conflicts(row["question"], protected, NEAR_DUPLICATE_THRESHOLD)]
    picked_ids = set(choose_ids([row["id"] for row in disjoint], max_items, seed))
    selected = [row for row in disjoint if row["id"] in picked_ids]
    info = {
        "unique_markets": len(unique),
        "min_bettors": chosen_floor[0],
        "min_volume": chosen_floor[1],
        "passed_quality": len(passing),
        "after_near_duplicate_collapse": len(collapsed),
        "after_dev_test_screen": len(disjoint),
        "selected": len(selected),
    }
    return selected, info


def _candidate(market: dict[str, Any]) -> dict[str, Any]:
    created_ms = int(market["createdTime"])
    resolution_ms = int(market["resolutionTime"])
    resolved = datetime.fromtimestamp(resolution_ms / 1000, UTC).date()
    return {
        "id": str(market["id"]),
        "question": " ".join(str(market["question"]).split()),
        "label": 1 if market["resolution"] == "YES" else 0,
        "forecast_due_date": forecast_due_date(created_ms, resolution_ms),
        "resolution_date": resolved.isoformat(),
        "unique_bettors": int(market.get("uniqueBettorCount") or 0),
        "volume": float(market.get("volume") or 0),
        "slug": market.get("slug") or "",
        "url": market.get("url") or "",
        "description": market.get("textDescription") or plain_text(market.get("description")),
    }


def criteria_as_of(description: str, due: date) -> str:
    """Criteria text as it stood on the due date, without later creator updates."""
    # Manifold appends dated creator updates to the description even after resolution.
    stop = len(description)
    for match in _REVISION_DATE.finditer(description):
        stamp = match.group(1)
        if stamp[0].isdigit() and "-" in stamp:
            revised = _safe_date(*map(int, stamp.split("-")))
        else:
            revised = next(iter(stated_event_dates(stamp, due)), None)
        if revised is None or revised >= due:
            stop = match.start()
            break
    if outcome := _RESOLVED_UPDATE.search(description, 0, stop):
        stop = outcome.start()
    return " ".join(description[:stop].split())


def to_row(candidate: dict[str, Any], description: str) -> dict[str, Any]:
    """Forecasting row for one selected market. Evidence starts empty."""
    criteria = criteria_as_of(description, date.fromisoformat(candidate["forecast_due_date"]))
    if len(criteria) > 1500:
        criteria = criteria[:1500].rsplit(" ", 1)[0]
    return {
        "id": candidate["id"],
        "label": candidate["label"],
        "forecast_due_date": candidate["forecast_due_date"],
        "resolution_date": candidate["resolution_date"],
        "split": "fresh",
        "question": candidate["question"],
        "background": "",
        "resolution_criteria": criteria,
        "evidence": [],
        "source": "manifold",
        "market_url": candidate["url"],
    }


def cache_name(params: dict[str, Any]) -> Path:
    """Stable cache path for one Manifold search parameter set."""
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:24]
    return CACHE_DIR / f"search-{digest}.json"


def get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None,
    cache: Path | None,
    *,
    offline: bool = False,
) -> Any:
    """GET JSON, reading and writing `cache` when a path is given."""
    if cache is not None and cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    if offline:
        raise RuntimeError(f"offline cache miss for {cache}")
    delay = 1.0
    last = "no response"
    for _attempt in range(5):
        try:
            response = session.get(url, params=params, timeout=45)
        except requests.RequestException as exc:
            last = type(exc).__name__
            time.sleep(delay)
            delay = min(delay * 2, 20)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            last = f"HTTP {response.status_code}"
            time.sleep(delay)
            delay = min(delay * 2, 20)
            continue
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("message") and "id" not in payload:
            raise RuntimeError(str(payload.get("message"))[:200])
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(temporary, cache)
        return payload
    raise RuntimeError(f"Manifold request failed ({last})")


def fetch_markets(
    session: requests.Session | None = None,
    created_floor: date | None = None,
    *,
    offline: bool = False,
) -> list[dict[str, Any]]:
    """Resolved binary markets from a resolve-date sweep, fixed terms, and a creation walk.

    Responses are cached under raw/manifold, so a rerun replays the same pages.
    """
    session = session or requests.Session()
    found: dict[str, dict[str, Any]] = {}

    def absorb(rows: Any) -> None:
        if not isinstance(rows, list):
            raise RuntimeError(f"Manifold search returned {type(rows).__name__}")
        for market in rows:
            if isinstance(market, dict) and market.get("id"):
                found[str(market["id"])] = market

    base = {"filter": "resolved", "contractType": "BINARY", "token": "ALL", "limit": 1000}
    for offset in (0, 1000):
        params = {**base, "sort": "resolve-date", "offset": offset}
        absorb(get_json(session, SEARCH_URL, params, cache_name(params), offline=offline))
    for term in TERMS:
        params = {**base, "sort": "resolve-date", "offset": 0, "term": term}
        absorb(get_json(session, SEARCH_URL, params, cache_name(params), offline=offline))
    before: int | None = None
    for _page in range(40):
        params = {**base, "sort": "newest"}
        if before is not None:
            params["beforeTime"] = before
        rows = get_json(session, SEARCH_URL, params, cache_name(params), offline=offline)
        absorb(rows)
        if not isinstance(rows, list) or not rows:
            break
        created = [
            int(market["createdTime"]) for market in rows if isinstance(market, dict) and market.get("createdTime")
        ]
        if not created:
            break
        oldest = min(created)
        if before is not None and oldest >= before:
            break
        before = oldest
        oldest_day = datetime.fromtimestamp(oldest / 1000, UTC).date()
        if created_floor is not None and oldest_day < created_floor:
            break
        if len(rows) < 1000:
            break
    return list(found.values())


def _description(session: requests.Session, market_id: str, *, offline: bool = False) -> str:
    cache = CACHE_DIR / f"market-{market_id}.json"
    payload = get_json(session, f"{MARKET_URL}/{market_id}", None, cache, offline=offline)
    if not isinstance(payload, dict):
        return ""
    text = payload.get("textDescription")
    if isinstance(text, str) and text.strip():
        return text
    return plain_text(payload.get("description"))


def generate(
    start: date,
    end: date,
    max_items: int,
    seed: int,
    protected_questions: list[str] | None = None,
    markets: list[dict[str, Any]] | None = None,
    session: requests.Session | None = None,
    *,
    offline: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build fresh rows. Pass `markets` to skip the network; descriptions are fetched unless provided."""
    session = session or requests.Session()
    raw = markets if markets is not None else fetch_markets(session, created_floor=start, offline=offline)
    selected, info = select_markets(
        raw,
        start,
        end,
        max_items,
        seed,
        protected_questions or [],
    )
    rows: list[dict[str, Any]] = []
    for candidate in selected:
        description = candidate.get("description") or ""
        if markets is None and not description:
            description = _description(session, candidate["id"], offline=offline)
        rows.append(to_row(candidate, description))
    rows.sort(key=lambda row: (row["forecast_due_date"], row["id"]))
    info["forecast_due_rule"] = (
        f"UTC date {LEAD_DAYS} days before resolution, or the creation date if that is later; "
        "dropped when the due date is not strictly before the resolution date"
    )
    info["source"] = "https://api.manifold.markets/v0/search-markets"
    if rows:
        info["forecast_due_min"] = rows[0]["forecast_due_date"]
        info["forecast_due_max"] = rows[-1]["forecast_due_date"]
        info["resolution_min"] = min(row["resolution_date"] for row in rows)
        info["resolution_max"] = max(row["resolution_date"] for row in rows)
    return rows, info


def _protected_questions() -> list[str]:
    questions: list[str] = []
    for name in ("dev", "test"):
        path = SPLITS_DIR / f"{name}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                questions.append(json.loads(line)["question"])
    return questions


def main(argv: list[str] | None = None) -> None:
    """Write a frozen fresh split and the exact command that produced it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m forecasting.fresh")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--max-items", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    command = "python -m forecasting.fresh " + " ".join(
        shlex.quote(part) for part in (argv if argv is not None else sys.argv[1:])
    )
    rows, info = generate(
        date.fromisoformat(args.start), date.fromisoformat(args.end), args.max_items, args.seed, _protected_questions()
    )
    write_jsonl(args.out, rows)
    COMMAND_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMMAND_PATH.write_text(command + "\n", encoding="utf-8")
    info["command"] = command
    info["rows"] = len(rows)
    SELECTION_PATH.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(
        "fresh rows=%s due=%s..%s floor=%s/%s",
        len(rows),
        info.get("forecast_due_min"),
        info.get("forecast_due_max"),
        info["min_bettors"],
        info["min_volume"],
    )


if __name__ == "__main__":
    main()
