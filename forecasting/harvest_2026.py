"""Harvest resolved 2026 binary markets for post-cutoff forecasting train and dev.

Resolution dates run from 2026-01-15 through 2026-09-28, strictly before the
locked fresh split. Raw API pages are cached under DATA_ROOT/raw so a rerun
with --offline is deterministic. Metaculus is skipped when resolutions need auth.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import requests

from forecasting.data import (
    DATA_ROOT,
    NEAR_DUPLICATE_THRESHOLD,
    load_jsonl,
    normalize_text,
    shingles,
    write_jsonl,
)
from forecasting.fresh import (
    MIN_WORDS,
    choose_ids,
    collapse_near_duplicates,
    conflicts,
    criteria_as_of,
    fetch_markets,
    forecast_due_date,
    get_json,
    horizon_reject_reason,
    plain_text,
    reject_reason,
)

logger = logging.getLogger(__name__)

WINDOW_START = date(2026, 1, 15)
WINDOW_END = date(2026, 9, 28)
TRAIN_END = date(2026, 8, 31)
DEV_START = date(2026, 9, 1)
DUE_FLOOR = date(2026, 1, 10)
FRESH_START = date(2026, 10, 1)
TRAIN_TARGET = 2000
DEV_TARGET = 300
TRAIN_MIN = 600
TRAIN_MAX = 2400
DEV_MIN = 150
DEV_MAX = 350
SEED = 2026
GROUP_CAP = 1
SOURCE_CAP = 0.45
SPORTS_CAP = 0.10
POLY_VOLUME_FLOOR = 10000.0
KALSHI_VOLUME_FLOOR = 200.0
MANIFOLD_BETTORS = 15
MANIFOLD_VOLUME = 200.0
POLY_URL = "https://gamma-api.polymarket.com/markets/keyset"
KALSHI_SERIES_URL = "https://api.elections.kalshi.com/trade-api/v2/series"
KALSHI_LIVE_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_HIST_URL = "https://api.elections.kalshi.com/trade-api/v2/historical/markets"
KALSHI_CUTOFF_URL = "https://api.elections.kalshi.com/trade-api/v2/historical/cutoff"
METACULUS_URL = "https://www.metaculus.com/api/posts/"
FRESH_PATH = DATA_ROOT / "search-v3" / "fresh.jsonl"
OUT_DIR = DATA_ROOT / "r4"
RAW_ROOT = DATA_ROOT / "raw"
POLY_END_MIN = date(2025, 10, 1)
POLY_END_MAX = date(2027, 2, 1)
KALSHI_KEEP_CATEGORIES = frozenset(
    {
        "Politics",
        "Elections",
        "Entertainment",
        "Economics",
        "Science and Technology",
        "Companies",
        "World",
        "Health",
        "Business",
        "Education",
        "Culture",
        "Social",
        "Transportation",
        "Financials",
        "Crypto",
        "Commodities",
        "Sports",
    }
)
KALSHI_DROP_FREQ = frozenset({"fifteen_min", "hourly", "daily"})
_JSON_LIST = re.compile(r"^\s*\[")
_NOISE = re.compile(
    r"(?i)("
    r"\b(?:bitcoin|btc|ethereum|eth|solana|xrp|doge|crypto)\b.{0,40}\b(?:price|above|below|hit|reach|up or down)\b|"
    r"\b(?:price|close)\b.{0,30}\b(?:bitcoin|btc|ethereum|eth|s&p|nasdaq|dow|gold|silver|oil|wti|brent)\b|"
    r"\b(?:up or down|up/down)\b|"
    r"\b(?:s&p|nasdaq|dow jones|spy|qqq)\b.{0,40}\b(?:above|below|hit|close|price)\b|"
    r"\b(?:gold|silver|platinum|crude|wti|brent|natural gas)\b.{0,30}\b(?:price|above|below|close)\b|"
    r"\b(?:usd|eur|jpy|gbp|fx|forex|exchange rate)\b.{0,30}\b(?:above|below|yen|dollar)\b|"
    r"\b(?:usd|eur|gbp|jpy|cad|aud|chf)(?:usd|eur|gbp|jpy|brl|mxn|cny|inr|krw|cad|aud|chf)\b|"
    r"\btreasury yield\b|\bfdv\b|"
    r"\b(?:temperature|rainfall|snowfall|precipitation|°|degrees fahrenheit|high temp)\b|"
    r"\b(?:will it rain|inches of rain|high(?:est)? temperature)\b|"
    r"\b(?:mention|tweet(?:s|ed)?|word count|how many times|say [\"'])\b|"
    r"\b(?:coinflip|coin flip|coin-flip|random number|dice roll)\b|"
    r"\b(?:spread|moneyline|point total|player props?|anytime touchdown)\b|"
    r"\b(?:receptions|receiving yards|rushing yards|passing yards|strikeouts)\b|"
    r"\b(?:end in a draw|leading at halftime|exact score|clean sheet|both teams to score)\b|"
    r"\b(?:opening weekend box office|views on (?:day|week) \d+|streams on luminate|ufc \d+)\b|"
    r"\b(?:nba|nfl|mlb|nhl|ncaa):"
    r")"
)
# Checked against the question title only (Polymarket descriptions begin with "This market will resolve...").
_QUESTION_NOISE = re.compile(
    r"(?i)("
    r"\bthis market\b|\banother market\b|\bother markets?\b|"
    r"\bwill i\b|\bam i\b|\bmy\b|"
    r"\bcommunity guidelines\b|\bwin on 202\d-\d{2}-\d{2}\b|"
    r"\bbetween\s+\$?[\d.,]+\s*(?:m|k|b|million|billion)?\s+and\s+\$?[\d.,]+\s*(?:m|k|b|million|billion)?\s*(?:views|box office|gross|tweets|posts|subscribers)\b"
    r")"
)
_SPORTS = re.compile(
    r"(?i)\b("
    r"nba|nfl|mlb|nhl|ncaa|fifa|uefa|premier league|la liga|serie a|bundesliga|"
    r"super bowl|world series|stanley cup|world cup|olympics?|grand slam|"
    r"playoffs?|championship|mvp|ballon|heisman|finals?"
    r")\b"
)
_SEASON_SPORTS = re.compile(
    r"(?i)\b("
    r"champion|championship|mvp|playoffs?|season|premiership|world series|"
    r"super bowl|stanley cup|world cup|title|pennant|premiership"
    r")\b"
)
_GAME_SPORTS = re.compile(
    r"(?i)\b("
    r"spread|total|moneyline|game|match|half|quarter|inning|yards|receptions|"
    r"touchdowns?|points|assists|rebounds|goals|vs\.?|versus"
    r")\b"
)
_OUTCOME_LEAK = re.compile(
    r"(?i)\b(?:resolved (?:to |as )?(?:yes|no)|"
    r"(?:the|this) market (?:has been |was |is being )resolv|"
    r"outcome is (?:yes|no)|settled (?:to )?(?:yes|no))\b"
)
_SELF_CONTAINED = re.compile(r"(?i)\b(will|who|which|whether|does|is|are|can|has|have)\b|\?")


def parse_day(value: Any) -> date | None:
    """Parse a date or timestamp into a UTC calendar day."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        stamp = value if value.tzinfo else value.replace(tzinfo=UTC)
        return stamp.astimezone(UTC).date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)):
        seconds = float(value) / 1000.0 if float(value) > 10_000_000_000 else float(value)
        return datetime.fromtimestamp(seconds, UTC).date()
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    if " " in text and "T" not in text:
        text = text.replace(" ", "T", 1)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).date()


def parse_ms(value: Any) -> int | None:
    """Parse a timestamp into Unix milliseconds."""
    day_stamp = None
    if isinstance(value, (int, float)):
        number = float(value)
        return int(number if number > 10_000_000_000 else number * 1000)
    parsed_day = parse_day(value)
    if parsed_day is None:
        return None
    day_stamp = datetime(parsed_day.year, parsed_day.month, parsed_day.day, tzinfo=UTC)
    if isinstance(value, str) and ("T" in value or " " in value):
        text = value.strip().replace("Z", "+00:00")
        if " " in text and "T" not in text:
            text = text.replace(" ", "T", 1)
        try:
            stamp = datetime.fromisoformat(text)
        except ValueError:
            return int(day_stamp.timestamp() * 1000)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        return int(stamp.timestamp() * 1000)
    return int(day_stamp.timestamp() * 1000)


def json_list(value: Any) -> list[Any]:
    """Decode a list that an API may have stored as a JSON string."""
    if isinstance(value, list):
        return value
    if isinstance(value, str) and _JSON_LIST.match(value):
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return parsed
    return []


def cache_path(source: str, params: dict[str, Any]) -> Path:
    """SHA-named JSON cache path for one raw response."""
    digest = hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:24]
    return RAW_ROOT / source / f"{digest}.json"


def fetch_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None,
    cache: Path,
    *,
    offline: bool,
) -> Any:
    """GET JSON with the same cache contract as the Manifold harvest."""
    return get_json(session, url, params, cache, offline=offline)


def month_starts(start: date, end: date) -> list[tuple[date, date]]:
    """Half-open month slices covering `[start, end)`."""
    slices: list[tuple[date, date]] = []
    cursor = date(start.year, start.month, 1)
    while cursor < end:
        nxt = date(cursor.year + 1, 1, 1) if cursor.month == 12 else date(cursor.year, cursor.month + 1, 1)
        slices.append((max(cursor, start), min(nxt, end)))
        cursor = nxt
    return slices


def polymarket_label(market: dict[str, Any]) -> int | None:
    """1/0 when the closed market settled cleanly to Yes or No."""
    outcomes = [str(item).strip().casefold() for item in json_list(market.get("outcomes"))]
    prices = json_list(market.get("outcomePrices"))
    if len(outcomes) != 2 or len(prices) != 2:
        return None
    try:
        numeric = [float(price) for price in prices]
    except (TypeError, ValueError):
        return None
    winners = [index for index, price in enumerate(numeric) if price >= 0.99]
    losers = [index for index, price in enumerate(numeric) if price <= 0.01]
    if len(winners) != 1 or len(losers) != 1:
        return None
    winner = outcomes[winners[0]]
    if winner in {"yes", "y"}:
        return 1
    if winner in {"no", "n"}:
        return 0
    return None


def kalshi_question(market: dict[str, Any]) -> str:
    """Title, plus the yes subtitle when the title alone is ambiguous."""
    title = " ".join(str(market.get("title") or "").split())
    subtitle = " ".join(str(market.get("yes_sub_title") or "").split())
    if subtitle and subtitle.casefold() not in title.casefold() and subtitle.casefold() not in {"yes", "no"}:
        return f"{title} ({subtitle})" if title else subtitle
    return title


def noise_reason(text: str, *, sports_ok: bool = False) -> str | None:
    """Drop price, weather, mention, game, meta, and personal markets."""
    if _NOISE.search(text):
        return "noise"
    if not sports_ok and _GAME_SPORTS.search(text) and _SPORTS.search(text):
        return "sports_game"
    return None


def text_reject_reason(question: str, criteria: str) -> str | None:
    """Shared text gates after a source has a clean binary question."""
    blob = f"{question} {criteria}".strip()
    if len(question.split()) < MIN_WORDS:
        return "too_short"
    if not _SELF_CONTAINED.search(question):
        return "not_self_contained"
    if _OUTCOME_LEAK.search(blob):
        return "outcome_leak"
    if _QUESTION_NOISE.search(question):
        return "noise"
    sports_ok = bool(_SEASON_SPORTS.search(blob) and not _GAME_SPORTS.search(blob))
    return noise_reason(blob, sports_ok=sports_ok)


def due_and_horizon(
    question: str, created_ms: int, resolution_ms: int, resolution: str
) -> tuple[str | None, str | None]:
    """Due date and a reject reason from the fresh horizon rule."""
    due_text = forecast_due_date(created_ms, resolution_ms)
    if due_text is None:
        return None, "no_forecast_day"
    due = date.fromisoformat(due_text)
    resolved = datetime.fromtimestamp(resolution_ms / 1000, UTC).date()
    if due >= resolved:
        return None, "no_forecast_day"
    if due < DUE_FLOOR:
        return None, "due_before_floor"
    horizon = horizon_reject_reason(question, due, resolved, resolution)
    if horizon:
        return None, horizon
    return due_text, None


def polymarket_candidate(market: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize one Gamma market, or return the reject reason."""
    if market.get("closed") is not True:
        return None, "unresolved"
    status = market.get("umaResolutionStatus")
    if status not in (None, "", "resolved"):
        return None, "unresolved"
    label = polymarket_label(market)
    if label is None:
        return None, "not_yes_no"
    question = " ".join(str(market.get("question") or "").split())
    criteria = " ".join(str(market.get("description") or "").split())
    text_reason = text_reject_reason(question, criteria)
    if text_reason:
        return None, text_reason
    volume = float(market.get("volumeNum") or market.get("volume") or 0)
    if volume < POLY_VOLUME_FLOOR:
        return None, "low_volume"
    resolved = parse_day(market.get("closedTime") or market.get("umaEndDate") or market.get("endDate"))
    created = parse_day(market.get("createdAt") or market.get("startDate"))
    resolution_ms = parse_ms(market.get("closedTime") or market.get("umaEndDate") or market.get("endDate"))
    created_ms = parse_ms(market.get("createdAt") or market.get("startDate"))
    if resolved is None or created is None or resolution_ms is None or created_ms is None:
        return None, "missing_time"
    if not WINDOW_START <= resolved <= WINDOW_END:
        return None, "outside_window"
    due_text, due_reason = due_and_horizon(question, created_ms, resolution_ms, "YES" if label else "NO")
    if due_reason:
        return None, due_reason
    events = market.get("events") if isinstance(market.get("events"), list) else []
    event = events[0] if events and isinstance(events[0], dict) else {}
    group = str(event.get("id") or event.get("slug") or market.get("slug") or market.get("id"))
    slug = str(event.get("slug") or market.get("slug") or "")
    sports = bool(_SPORTS.search(f"{question} {event.get('title') or ''}"))
    return {
        "id": f"polymarket-{market['id']}",
        "question": question,
        "background": "",
        "resolution_criteria": criteria[:1500],
        "forecast_due_date": due_text,
        "resolution_date": resolved.isoformat(),
        "label": label,
        "source": "polymarket",
        "market_url": f"https://polymarket.com/event/{slug}" if slug else "https://polymarket.com",
        "group": f"polymarket:{group}",
        "volume": volume,
        "unique_bettors": 0,
        "sports": sports,
    }, None


def kalshi_candidate(market: dict[str, Any], category: str = "") -> tuple[dict[str, Any] | None, str | None]:
    """Normalize one Kalshi market, or return the reject reason."""
    if str(market.get("market_type") or "binary") != "binary":
        return None, "not_binary"
    if market.get("mve_collection_ticker"):
        return None, "not_binary"
    result = str(market.get("result") or "").strip().casefold()
    if result not in {"yes", "no"}:
        return None, "not_yes_no"
    question = kalshi_question(market)
    criteria = " ".join(str(market.get("rules_primary") or market.get("rules_secondary") or "").split())
    text_reason = text_reject_reason(question, criteria)
    if text_reason:
        return None, text_reason
    volume = float(market.get("volume_fp") or market.get("volume") or 0)
    if volume < KALSHI_VOLUME_FLOOR:
        return None, "low_volume"
    resolved = parse_day(market.get("settlement_ts") or market.get("close_time"))
    created = parse_day(market.get("open_time") or market.get("created_time"))
    resolution_ms = parse_ms(market.get("settlement_ts") or market.get("close_time"))
    created_ms = parse_ms(market.get("open_time") or market.get("created_time"))
    if resolved is None or created is None or resolution_ms is None or created_ms is None:
        return None, "missing_time"
    if not WINDOW_START <= resolved <= WINDOW_END:
        return None, "outside_window"
    due_text, due_reason = due_and_horizon(question, created_ms, resolution_ms, "YES" if result == "yes" else "NO")
    if due_reason:
        return None, due_reason
    event = str(market.get("event_ticker") or market.get("ticker"))
    sports = category == "Sports" or bool(_SPORTS.search(question))
    return {
        "id": f"kalshi-{market['ticker']}",
        "question": question,
        "background": "",
        "resolution_criteria": criteria[:1500],
        "forecast_due_date": due_text,
        "resolution_date": resolved.isoformat(),
        "label": 1 if result == "yes" else 0,
        "source": "kalshi",
        "market_url": f"https://kalshi.com/markets/{event.lower()}",
        "group": f"kalshi:{event}",
        "volume": volume,
        "unique_bettors": 0,
        "sports": sports,
    }, None


def manifold_candidate(market: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize one Manifold market with the fresh quality and horizon gates."""
    reason = reject_reason(market, WINDOW_START, WINDOW_END, MANIFOLD_BETTORS, MANIFOLD_VOLUME)
    if reason:
        return None, reason
    question = " ".join(str(market.get("question") or "").split())
    description = str(market.get("textDescription") or plain_text(market.get("description")) or "")
    created_ms = int(market["createdTime"])
    resolution_ms = int(market["resolutionTime"])
    due_text = forecast_due_date(created_ms, resolution_ms)
    if due_text is None:
        return None, "no_forecast_day"
    if date.fromisoformat(due_text) < DUE_FLOOR:
        return None, "due_before_floor"
    criteria = criteria_as_of(description, date.fromisoformat(due_text))
    text_reason = text_reject_reason(question, criteria)
    if text_reason:
        return None, text_reason
    resolved = datetime.fromtimestamp(resolution_ms / 1000, UTC).date()
    return {
        "id": f"manifold-{market['id']}",
        "question": question,
        "background": "",
        "resolution_criteria": criteria[:1500],
        "forecast_due_date": due_text,
        "resolution_date": resolved.isoformat(),
        "label": 1 if market.get("resolution") == "YES" else 0,
        "source": "manifold",
        "market_url": market.get("url") or f"https://manifold.markets/{market.get('slug') or market['id']}",
        "group": f"manifold:{market['id']}",
        "volume": float(market.get("volume") or 0),
        "unique_bettors": int(market.get("uniqueBettorCount") or 0),
        "sports": bool(_SPORTS.search(question)),
        "manifold_id": str(market["id"]),
        "description": description,
    }, None


def keep_kalshi_series(series: dict[str, Any]) -> bool:
    """Keep series that can yield non-noise resolved questions."""
    category = str(series.get("category") or "")
    frequency = str(series.get("frequency") or "")
    title = str(series.get("title") or "")
    ticker = str(series.get("ticker") or "")
    if category not in KALSHI_KEEP_CATEGORIES or frequency in KALSHI_DROP_FREQ:
        return False
    blob = f"{title} {ticker}"
    if category == "Sports":
        return bool(_SEASON_SPORTS.search(blob) and not _GAME_SPORTS.search(blob))
    if category in {"Crypto", "Financials", "Commodities"} and noise_reason(blob):
        return False
    return noise_reason(blob, sports_ok=True) is None


def cap_groups(rows: list[dict[str, Any]], limit: int = GROUP_CAP) -> list[dict[str, Any]]:
    """Keep the highest-volume rows in each event group."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["group"])].append(row)
    kept: list[dict[str, Any]] = []
    for items in grouped.values():
        items.sort(key=lambda row: (row["volume"], row["unique_bettors"], row["id"]), reverse=True)
        kept.extend(items[:limit])
    return kept


def protected_index(questions: list[str]) -> list[dict[str, Any]]:
    """Normalized fresh questions for exact and near-duplicate screening."""
    return [
        {"norm": normalize_text(question), "shingles": shingles(normalize_text(question))}
        for question in questions
        if question.strip()
    ]


def drop_fresh_overlap(rows: list[dict[str, Any]], protected: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop harvest rows that duplicate a locked fresh question."""
    return [row for row in rows if not conflicts(row["question"], protected, NEAR_DUPLICATE_THRESHOLD)]


def split_pools(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Chronological train and dev pools by resolution date."""
    train = [row for row in rows if WINDOW_START <= date.fromisoformat(row["resolution_date"]) <= TRAIN_END]
    dev = [row for row in rows if DEV_START <= date.fromisoformat(row["resolution_date"]) <= WINDOW_END]
    return train, dev


def _rank(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    order = {item: index for index, item in enumerate(choose_ids([row["id"] for row in rows], len(rows), seed))}
    return sorted(rows, key=lambda row: order[row["id"]])


def _rebalance_sources(chosen: list[dict[str, Any]], ranked: list[dict[str, Any]], cap: float) -> list[dict[str, Any]]:
    """Swap excess rows from a dominant source when another source can replace them."""
    selected = list(chosen)
    chosen_ids = {row["id"] for row in selected}
    limit = int(len(selected) * cap)
    for source, count in Counter(row["source"] for row in selected).most_common():
        extra = count - limit
        if extra <= 0:
            continue
        replacements = [row for row in ranked if row["id"] not in chosen_ids and row["source"] != source]
        victims = [row for row in reversed(selected) if row["source"] == source]
        for victim in victims:
            if extra <= 0 or not replacements:
                break
            replacement = next((row for row in replacements if row["label"] == victim["label"]), None)
            if replacement is None:
                continue
            selected.remove(victim)
            chosen_ids.remove(victim["id"])
            selected.append(replacement)
            chosen_ids.add(replacement["id"])
            replacements.remove(replacement)
            extra -= 1
    return selected


def select_balanced(rows: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic per-source 50/50 sample so platform phrasing never correlates with the label."""
    ranked = _rank(rows, seed)
    sports_budget = int(target * SPORTS_CAP)
    by_src_lbl: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in ranked:
        by_src_lbl[(row["source"], row["label"])].append(row)
    sources = sorted({row["source"] for row in ranked})
    max_pairs = {s: min(len(by_src_lbl[(s, 1)]), len(by_src_lbl[(s, 0)])) for s in sources}
    cap_pairs = int((target // 2) * SOURCE_CAP)
    # Water-fill balanced pairs evenly across sources up to target // 2.
    alloc = dict.fromkeys(sources, 0)
    need = target // 2
    while need > 0:
        progressed = False
        for s in sources:
            limit = min(max_pairs[s], cap_pairs) if len(sources) > 1 else max_pairs[s]
            if need > 0 and alloc[s] < limit:
                alloc[s] += 1
                need -= 1
                progressed = True
        if not progressed:
            # Relax cap_pairs if total balanced pool across capped sources < target // 2.
            for s in sources:
                if need > 0 and alloc[s] < max_pairs[s]:
                    alloc[s] += 1
                    need -= 1
                    progressed = True
        if not progressed:
            break
    chosen: list[dict[str, Any]] = []
    sports_used = 0
    for s in sources:
        k = alloc[s]
        for label in (1, 0):
            taken = 0
            for row in by_src_lbl[(s, label)]:
                if taken >= k:
                    break
                if row.get("sports") and sports_used >= sports_budget:
                    continue
                chosen.append(row)
                if row.get("sports"):
                    sports_used += 1
                taken += 1
        # Trim any source mismatch caused by sports cap to keep exact 50/50 per source.
        pos = [r for r in chosen if r["source"] == s and r["label"] == 1]
        neg = [r for r in chosen if r["source"] == s and r["label"] == 0]
        m = min(len(pos), len(neg))
        if len(pos) != m or len(neg) != m:
            drop_ids = {r["id"] for r in pos[m:] + neg[m:]}
            chosen = [r for r in chosen if r["id"] not in drop_ids]
    return chosen


def select_natural(rows: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    """Deterministic sample that keeps the pool's label rate."""
    ranked = _rank(rows, seed)
    chosen: list[dict[str, Any]] = []
    sports_budget = max(1, int(target * SPORTS_CAP))
    for row in ranked:
        if len(chosen) >= target:
            break
        if row.get("sports") and sum(1 for item in chosen if item.get("sports")) >= sports_budget:
            continue
        chosen.append(row)
    return _rebalance_sources(chosen, ranked, SOURCE_CAP)


def to_output_row(candidate: dict[str, Any], split: str) -> dict[str, Any]:
    """Fresh-schema row with empty evidence."""
    return {
        "id": candidate["id"],
        "question": candidate["question"],
        "background": candidate.get("background") or "",
        "resolution_criteria": candidate.get("resolution_criteria") or "",
        "forecast_due_date": candidate["forecast_due_date"],
        "resolution_date": candidate["resolution_date"],
        "label": int(candidate["label"]),
        "source": candidate["source"],
        "market_url": candidate["market_url"],
        "split": split,
        "docs": [],
        "evidence": [],
        "evidence_attempted": False,
    }


def mix_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Label, source, and month mix for one split."""
    if not rows:
        return {"count": 0}
    labels = Counter(int(row["label"]) for row in rows)
    return {
        "count": len(rows),
        "y_mean": labels[1] / len(rows),
        "labels": {str(key): labels[key] for key in sorted(labels)},
        "sources": dict(Counter(row["source"] for row in rows)),
        "months": dict(Counter(row["resolution_date"][:7] for row in rows)),
        "resolution_min": min(row["resolution_date"] for row in rows),
        "resolution_max": max(row["resolution_date"] for row in rows),
        "due_min": min(row["forecast_due_date"] for row in rows),
        "due_max": max(row["forecast_due_date"] for row in rows),
        "sports": sum(1 for row in rows if row.get("sports")),
    }


def fetch_polymarket(session: requests.Session, *, offline: bool) -> list[dict[str, Any]]:
    """Closed Polymarket markets whose scheduled end date can cover the window."""
    found: dict[str, dict[str, Any]] = {}
    for start, end in month_starts(POLY_END_MIN, POLY_END_MAX):
        cursor = None
        pages = 0
        while pages < 400:
            params: dict[str, Any] = {
                "closed": "true",
                "limit": 100,
                "end_date_min": start.isoformat(),
                "end_date_max": end.isoformat(),
                "volume_num_min": int(POLY_VOLUME_FLOOR),
            }
            if cursor:
                params["after_cursor"] = cursor
            payload = fetch_json(session, POLY_URL, params, cache_path("polymarket", params), offline=offline)
            if not isinstance(payload, dict):
                raise RuntimeError("Polymarket keyset response is not an object")
            rows = payload.get("markets")
            if not isinstance(rows, list):
                raise RuntimeError("Polymarket keyset response is missing markets")
            for market in rows:
                if isinstance(market, dict) and market.get("id"):
                    found[str(market["id"])] = market
            pages += 1
            cursor = payload.get("next_cursor")
            if not rows or not cursor:
                break
        logger.info("polymarket %s..%s pages=%s unique=%s", start, end, pages, len(found))
    return list(found.values())


def _paginate_kalshi(
    session: requests.Session,
    url: str,
    base: dict[str, Any],
    *,
    offline: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor = None
    for _page in range(50):
        params = dict(base)
        if cursor:
            params["cursor"] = cursor
        payload = fetch_json(session, url, params, cache_path("kalshi", {"url": url, **params}), offline=offline)
        if not isinstance(payload, dict):
            raise RuntimeError("Kalshi markets response is not an object")
        markets = payload.get("markets")
        if not isinstance(markets, list):
            raise RuntimeError("Kalshi markets response is missing markets")
        rows.extend(market for market in markets if isinstance(market, dict))
        cursor = payload.get("cursor")
        if not markets or not cursor:
            break
    return rows


def fetch_kalshi(session: requests.Session, *, offline: bool) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Settled Kalshi markets from live and historical endpoints, keyed by series."""
    series_payload = fetch_json(
        session, KALSHI_SERIES_URL, {"limit": 20000}, cache_path("kalshi", {"series": True}), offline=offline
    )
    series_rows = series_payload.get("series") if isinstance(series_payload, dict) else None
    if not isinstance(series_rows, list):
        raise RuntimeError("Kalshi series response is missing series")
    cutoff = fetch_json(session, KALSHI_CUTOFF_URL, {}, cache_path("kalshi", {"cutoff": True}), offline=offline)
    logger.info("kalshi cutoff %s", cutoff)
    categories: dict[str, str] = {}
    found: dict[str, dict[str, Any]] = {}
    kept_series = [row for row in series_rows if isinstance(row, dict) and keep_kalshi_series(row)]
    min_close = int(datetime(2026, 1, 8, tzinfo=UTC).timestamp())
    max_close = int(datetime(2026, 10, 6, tzinfo=UTC).timestamp())
    for index, series in enumerate(kept_series, start=1):
        ticker = str(series.get("ticker") or "")
        if not ticker:
            continue
        categories[ticker] = str(series.get("category") or "")
        base = {"limit": 1000, "series_ticker": ticker, "min_close_ts": min_close, "max_close_ts": max_close}
        for market in _paginate_kalshi(session, KALSHI_HIST_URL, base, offline=offline):
            if market.get("ticker"):
                found[str(market["ticker"])] = market
        if index % 200 == 0:
            logger.info("kalshi series %s/%s markets=%s", index, len(kept_series), len(found))
    return list(found.values()), categories


def probe_metaculus(session: requests.Session, *, offline: bool) -> str:
    """Return a skip reason unless resolved binary labels are present without auth."""
    params = {"limit": 2, "statuses": "resolved", "forecast_type": "binary"}
    try:
        payload = fetch_json(session, METACULUS_URL, params, cache_path("metaculus", params), offline=offline)
    except (RuntimeError, requests.RequestException) as exc:
        return f"request failed: {exc}"
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or not results:
        return "no resolved binary posts"
    question = results[0].get("question") if isinstance(results[0], dict) else None
    if not isinstance(question, dict) or question.get("resolution") in (None, ""):
        return "resolved binary posts omit resolution without auth"
    return ""


def fill_manifold_criteria(
    session: requests.Session,
    rows: list[dict[str, Any]],
    *,
    offline: bool,
) -> None:
    """Load Manifold descriptions and cut criteria at the due date."""
    for row in rows:
        if row["source"] != "manifold":
            continue
        description = row.get("description") or ""
        if not description:
            market_id = row["manifold_id"]
            cache = RAW_ROOT / "manifold" / f"market-{market_id}.json"
            payload = get_json(
                session,
                f"https://api.manifold.markets/v0/market/{market_id}",
                None,
                cache,
                offline=offline,
            )
            if isinstance(payload, dict):
                text = payload.get("textDescription")
                description = (
                    text if isinstance(text, str) and text.strip() else plain_text(payload.get("description"))
                )
        criteria = criteria_as_of(description, date.fromisoformat(row["forecast_due_date"]))
        if len(criteria) > 1500:
            criteria = criteria[:1500].rsplit(" ", 1)[0]
        row["resolution_criteria"] = criteria
        if _OUTCOME_LEAK.search(f"{row['question']} {criteria}"):
            row["leak"] = True


def harvest(*, offline: bool = False) -> dict[str, Any]:
    """Fetch, filter, split, and write the 2026 train and dev sets."""
    session = requests.Session()
    session.headers["User-Agent"] = "halo-ft-meta-harvest/1.0"
    reasons: Counter[str] = Counter()
    fetched = {"polymarket": 0, "kalshi": 0, "manifold": 0, "metaculus": 0}
    kept_source = Counter()
    metaculus_skip = probe_metaculus(session, offline=offline)
    if metaculus_skip:
        logger.info("skip metaculus: %s", metaculus_skip)
    poly = fetch_polymarket(session, offline=offline)
    fetched["polymarket"] = len(poly)
    kalshi, categories = fetch_kalshi(session, offline=offline)
    fetched["kalshi"] = len(kalshi)
    manifold = fetch_markets(session, created_floor=date(2024, 12, 1), offline=offline)
    fetched["manifold"] = len(manifold)
    candidates: list[dict[str, Any]] = []
    for market in poly:
        row, reason = polymarket_candidate(market)
        if reason:
            reasons[f"polymarket:{reason}"] += 1
        elif row:
            candidates.append(row)
            kept_source["polymarket"] += 1
    for market in kalshi:
        ticker = str(market.get("ticker") or "")
        series_ticker = ticker.split("-")[0] if ticker else ""
        row, reason = kalshi_candidate(market, categories.get(series_ticker, ""))
        if reason:
            reasons[f"kalshi:{reason}"] += 1
        elif row:
            candidates.append(row)
            kept_source["kalshi"] += 1
    for market in manifold:
        row, reason = manifold_candidate(market)
        if reason:
            reasons[f"manifold:{reason}"] += 1
        elif row:
            candidates.append(row)
            kept_source["manifold"] += 1
    grouped = cap_groups(candidates)
    reasons["group_cap"] = len(candidates) - len(grouped)
    collapsed = collapse_near_duplicates(grouped, NEAR_DUPLICATE_THRESHOLD)
    reasons["near_duplicate"] = len(grouped) - len(collapsed)
    fresh_questions = [row["question"] for row in load_jsonl(FRESH_PATH)]
    disjoint = drop_fresh_overlap(collapsed, protected_index(fresh_questions))
    reasons["fresh_overlap"] = len(collapsed) - len(disjoint)
    fill_manifold_criteria(session, disjoint, offline=offline)
    leaked = [row for row in disjoint if row.get("leak")]
    reasons["outcome_leak_after_criteria"] = len(leaked)
    clean = [row for row in disjoint if not row.get("leak")]
    train_pool, dev_pool = split_pools(clean)
    if len(train_pool) < TRAIN_MIN:
        raise RuntimeError(f"train pool {len(train_pool)} is below {TRAIN_MIN}")
    train_n = min(TRAIN_TARGET, len(train_pool))
    train_pick = select_balanced(train_pool, train_n - train_n % 2, SEED)
    if not TRAIN_MIN <= len(train_pick) <= TRAIN_MAX:
        raise RuntimeError(f"train selection produced {len(train_pick)} rows")
    y_mean = sum(row["label"] for row in train_pick) / len(train_pick)
    if not 0.48 <= y_mean <= 0.52:
        raise RuntimeError(f"train y_mean {y_mean} is outside 0.48..0.52")
    if len(dev_pool) < DEV_MIN:
        raise RuntimeError(f"dev pool {len(dev_pool)} is below {DEV_MIN}")
    dev_pick = select_natural(dev_pool, min(DEV_TARGET, DEV_MAX, len(dev_pool)), SEED + 1)
    if not DEV_MIN <= len(dev_pick) <= DEV_MAX:
        raise RuntimeError(f"dev selection produced {len(dev_pick)} rows")
    if max(row["resolution_date"] for row in train_pick) >= min(row["resolution_date"] for row in dev_pick):
        raise RuntimeError("train resolution dates are not strictly before dev")
    if max(row["resolution_date"] for row in dev_pick) >= FRESH_START.isoformat():
        raise RuntimeError("dev resolution reaches the fresh split")
    protected = protected_index(fresh_questions)
    overlap = sum(
        1 for row in train_pick + dev_pick if conflicts(row["question"], protected, NEAR_DUPLICATE_THRESHOLD)
    )
    if overlap:
        raise RuntimeError(f"{overlap} selected rows overlap fresh")
    train_rows = [
        to_output_row(row, "train_2026")
        for row in sorted(train_pick, key=lambda row: (row["resolution_date"], row["id"]))
    ]
    dev_rows = [
        to_output_row(row, "dev_2026") for row in sorted(dev_pick, key=lambda row: (row["resolution_date"], row["id"]))
    ]
    write_jsonl(OUT_DIR / "train_2026.jsonl", train_rows)
    write_jsonl(OUT_DIR / "dev_2026.jsonl", dev_rows)
    report = {
        "fetched": fetched,
        "kept_before_group_cap": dict(kept_source),
        "reject_reasons": dict(reasons),
        "floors": {
            "polymarket_volume": POLY_VOLUME_FLOOR,
            "kalshi_volume": KALSHI_VOLUME_FLOOR,
            "manifold_bettors": MANIFOLD_BETTORS,
            "manifold_volume": MANIFOLD_VOLUME,
        },
        "pools": {"train": len(train_pool), "dev": len(dev_pool)},
        "train": mix_report(train_pick),
        "dev": mix_report(dev_pick),
        "overlap_fresh": overlap,
        "skipped": {"metaculus": metaculus_skip or None},
        "offline": offline,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "harvest_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(
        "train=%s y=%.3f dev=%s y=%.3f overlap=%s",
        report["train"]["count"],
        report["train"]["y_mean"],
        report["dev"]["count"],
        report["dev"]["y_mean"],
        overlap,
    )
    return report


def main(argv: list[str] | None = None) -> None:
    """Write train_2026, dev_2026, and the harvest report."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m forecasting.harvest_2026")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    report = harvest(offline=args.offline)
    logger.info(
        "%s",
        json.dumps(
            {key: report[key] for key in ("train", "dev", "floors", "skipped", "overlap_fresh", "pools")}, indent=2
        ),
    )


if __name__ == "__main__":
    main()
