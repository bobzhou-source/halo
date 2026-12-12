"""Pinned Future-as-Label release, chronological splits, and contamination audit.

Train, dev, and test are cut on forecast due date. The audit drops a train row
that exactly or nearly duplicates dev, test, or fresh, and a dev row that
duplicates test. Test rows stay as released.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from datetime import date, datetime
from itertools import chain
from pathlib import Path
from typing import Any

from datasets import load_dataset

logger = logging.getLogger(__name__)

DATASET_ID = "LightningRodLabs/future-as-label-paper-training-dataset"
DATASET_REVISION = "a7b6dcd4cf32501ce51b0a6c1a264af41288ca86"
RELEASE_TRAIN_COUNT = 5265
RELEASE_TEST_COUNT = 500
DEV_TARGET = 300
DATA_ROOT = Path("/Users/b/Code/halo-wt/ftmeta-data")
SPLITS_DIR = DATA_ROOT / "splits"
AUDIT_PATH = DATA_ROOT / "audit" / "contamination.json"

SAME_EVENT_THRESHOLD = 0.80
TRAIN_RL_TARGET = 2500
READY_CLOSED_BOOK = SPLITS_DIR / "READY_closed_book"

# Prefix filtering keeps every pair at or above the floor.
# The drop threshold sits above the template-similarity band; see JUSTIFICATION.
PAIR_FLOOR = 0.55
NEAR_DUPLICATE_THRESHOLD = 0.69
SHINGLE_WIDTH = 5
COMPARISONS = (
    ("train", "dev"),
    ("train", "test"),
    ("train", "fresh"),
    ("dev", "test"),
)
JUSTIFICATION = (
    "Normalized question text is NFKC-casefolded, with non-alphanumeric runs collapsed "
    "to one space. Exact means those strings are equal. Near-duplicate means character "
    "5-gram Jaccard of at least 0.69. Candidates come from a rare-shingle prefix filter "
    "at 0.55 (one extra token, so a pair at or above 0.55 is not missed) and are confirmed "
    "by exact set intersection. Every pair on this release from 0.66 to 0.74 was read. "
    "The highest score between two different events is 0.6845, an expedited-removal "
    "injunction versus a USAID shutdown that share a legal template. From 0.6911 upward "
    "the pairs are one event with a different deadline, strike, or spelling. 0.69 sits in that gap."
)

_MONTHS = (
    "january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|"
    "august|aug|september|sept|sep|october|oct|november|nov|december|dec"
)
_YEAR = r"(?:19|20)\d{2}"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE = re.compile(
    rf"\b(?:{_YEAR}\s+\d{{1,2}}\s+\d{{1,2}}|\d{{1,2}}\s+\d{{1,2}}\s+{_YEAR}|"
    rf"(?:{_MONTHS})\s+{_YEAR}|(?:{_MONTHS})\s+{_DAY}(?:\s+{_YEAR})?|"
    rf"{_DAY}\s+(?:{_MONTHS})(?:\s+{_YEAR})?|{_YEAR})\b"
)
_NUMBER = re.compile(r"\d+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_PROMPT_RE = re.compile(
    r"Question:\s*\n(?P<question>.*?)\n\s*"
    r"(?:Background:\s*\n(?P<background>.*?)\n\s*)?"
    r"Resolution Criteria:\s*\n(?P<criteria>.*?)\n\s*"
    r"Today's date:\s*\n\s*(?P<today>\d{4}-\d{2}-\d{2})",
    re.DOTALL,
)


def normalize_text(text: str) -> str:
    """Fold a question to the string used for exact and near-duplicate comparison."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return _NON_ALNUM.sub(" ", folded).strip()


def _mask_dates(normalized: str) -> str:
    return " ".join(_DATE.sub(" date ", normalized).split())


def shingles(normalized: str) -> frozenset[int]:
    """Character 5-gram hashes of already-normalized text."""
    if not normalized:
        return frozenset()
    if len(normalized) <= SHINGLE_WIDTH:
        digest = hashlib.blake2s(normalized.encode(), digest_size=8).digest()
        return frozenset({int.from_bytes(digest, "little")})
    raw = normalized.encode()
    grams: set[int] = set()
    for start in range(len(normalized) - SHINGLE_WIDTH + 1):
        digest = hashlib.blake2s(raw[start : start + SHINGLE_WIDTH], digest_size=8).digest()
        grams.add(int.from_bytes(digest, "little"))
    return frozenset(grams)


def jaccard(left: frozenset[int], right: frozenset[int]) -> float:
    """Exact Jaccard of two shingle sets."""
    if not left and not right:
        return 1.0
    if len(left) > len(right):
        left, right = right, left
    intersection = sum(1 for gram in left if gram in right)
    union = len(left) + len(right) - intersection
    return intersection / union if union else 1.0


def jaccard_text(left: str, right: str) -> float:
    """Character 5-gram Jaccard of two raw questions."""
    return jaccard(shingles(normalize_text(left)), shingles(normalize_text(right)))


def _prefix_length(size: int, threshold: float) -> int:
    if size <= 0:
        return 0
    # +2 instead of +1: one extra token, so the filter cannot miss a pair at `threshold`.
    return min(size, max(1, size - math.ceil(threshold * size) + 2))


def _date_text(value: Any) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value)
    if len(text) < 10:
        raise ValueError(f"unusable date {text!r}")
    return text[:10]


def parse_release_prompt(content: str) -> dict[str, str]:
    """Pull question, optional background, resolution criteria, and the prompt date."""
    match = _PROMPT_RE.search(content)
    if match is None:
        raise ValueError("release prompt is missing question, criteria, or date")
    return {
        "question": match.group("question").strip(),
        "background": (match.group("background") or "").strip(),
        "resolution_criteria": match.group("criteria").strip(),
        "prompt_date": match.group("today"),
    }


def release_row(row: Mapping[str, Any], release_split: str) -> dict[str, Any]:
    """Map one pinned-release row onto the forecasting schema. `release_split` is train or test."""
    sample_id = row.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a non-empty string")
    answer = row.get("correct_answer")
    if isinstance(answer, bool) or answer not in (0, 1):
        raise ValueError(f"correct_answer must be 0 or 1, got {answer!r}")
    messages = row.get("prompt")
    if not isinstance(messages, list) or len(messages) != 1:
        raise ValueError("prompt must be one user message")
    content = messages[0].get("content") if isinstance(messages[0], Mapping) else None
    if not isinstance(content, str):
        raise ValueError("prompt content must be a string")
    parsed = parse_release_prompt(content)
    question = str(row.get("question_text") or "").strip()
    if parsed["question"] != question:
        raise ValueError(f"question_text does not match the prompt for {sample_id}")
    due = _date_text(row.get("prediction_date"))
    if parsed["prompt_date"] != due:
        raise ValueError(f"prompt date does not match prediction_date for {sample_id}")
    resolved = _date_text(row.get("resolution_date"))
    if resolved < due:
        raise ValueError(f"resolution_date precedes forecast_due_date for {sample_id}")
    return {
        "id": sample_id,
        "label": int(answer),
        "forecast_due_date": due,
        "resolution_date": resolved,
        "split": release_split,
        "question": question,
        "background": parsed["background"],
        "resolution_criteria": parsed["resolution_criteria"],
        "evidence": [],
        "source": "future_as_label",
    }


def select_dev_dates(dates: list[str], horizon: str, target: int = DEV_TARGET) -> set[str]:
    """Latest whole due-dates strictly before `horizon`, with a count closest to `target`.

    A tie prefers the side that does not exceed `target`. The chosen dates are a
    contiguous suffix of the eligible calendar, so train stays strictly earlier.
    """
    counts = Counter(day for day in dates if day < horizon)
    if not counts:
        raise ValueError("no release-train row is strictly before the test horizon")
    best_rank: tuple[int, int, int] | None = None
    best_days: list[str] = []
    total = 0
    window: list[str] = []
    for day in sorted(counts, reverse=True):
        total += counts[day]
        window.append(day)
        rank = (abs(total - target), 0 if total <= target else 1, total)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_days = list(window)
        if total > target:
            break
    return set(best_days)


def assign_splits(
    rows: list[dict[str, Any]], target: int = DEV_TARGET
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return train, dev, test, and the temporal holdout.

    Test is the release final split. Dev is the latest release-train days strictly
    before the earliest test due date. Train is the earlier remainder. Release-train
    rows on or after the test horizon are held out: they cannot be dev, and putting
    them in train would place them after dev.
    """
    test = [dict(row) for row in rows if row["split"] == "test"]
    pool = [dict(row) for row in rows if row["split"] == "train"]
    if not test:
        raise ValueError("the release test split is empty")
    horizon = min(row["forecast_due_date"] for row in test)
    dev_days = select_dev_dates([row["forecast_due_date"] for row in pool], horizon, target)
    dev = [row for row in pool if row["forecast_due_date"] in dev_days]
    train = [row for row in pool if row["forecast_due_date"] < horizon and row["forecast_due_date"] not in dev_days]
    holdout = [row for row in pool if row["forecast_due_date"] >= horizon]
    for name, group in (("train", train), ("dev", dev), ("test", test)):
        for row in group:
            row["split"] = name
    _require_chronology(train, dev, test)
    return _sort_rows(train), _sort_rows(dev), _sort_rows(test), _sort_rows(holdout)


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (row["forecast_due_date"], row["id"]))


def _require_chronology(train: list[dict[str, Any]], dev: list[dict[str, Any]], test: list[dict[str, Any]]) -> None:
    if not train or not dev:
        raise ValueError("chronological split produced an empty train or dev set")
    train_last = max(row["forecast_due_date"] for row in train)

    dev_first = min(row["forecast_due_date"] for row in dev)
    dev_last = max(row["forecast_due_date"] for row in dev)
    test_first = min(row["forecast_due_date"] for row in test)
    if not (train_last < dev_first < test_first and dev_last < test_first):
        raise ValueError(f"temporal order failed: train {train_last}, dev {dev_first}..{dev_last}, test {test_first}")


def _empty_counts() -> dict[str, dict[str, int]]:
    edges = {f"{left}_{right}": 0 for left, right in COMPARISONS}
    return {"exact": dict(edges), "near": dict(edges), "same_event": dict.fromkeys(edges.keys() - {"dev_test"}, 0)}


def find_contamination(
    rows: list[dict[str, Any]],
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
    floor: float = PAIR_FLOOR,
) -> dict[str, Any]:
    """Flag exact/near questions across splits, and date-masked same-event pairs against train."""
    if not 0 < floor <= threshold <= 1:
        raise ValueError("floor and threshold must satisfy 0 < floor <= threshold <= 1")
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        norm = normalize_text(str(row.get("question") or ""))
        if not norm:
            raise ValueError(f"empty question for {row.get('id')}")
        masked = _mask_dates(norm)
        by_split[row["split"]].append(
            {
                "id": row["id"],
                "split": row["split"],
                "question": row["question"],
                "norm": norm,
                "shingles": shingles(norm),
                "masked_shingles": shingles(masked) if masked != norm else None,
                "numbers": _NUMBER.findall(masked),
            }
        )
    flagged: list[dict[str, Any]] = []
    borderline: list[dict[str, Any]] = []
    counts = _empty_counts()
    for left_name, right_name in COMPARISONS:
        left, right = by_split[left_name], by_split[right_name]
        if not left or not right:
            continue
        edge = f"{left_name}_{right_name}"
        pairs: dict[tuple[str, str], dict[str, Any]] = {}
        for a, b, score in _similar_pairs(left, right, floor):
            exact = a["norm"] == b["norm"]
            pair = _pair(a, b, edge, score, exact)
            if exact or score >= threshold:
                counts["exact" if exact else "near"][edge] += 1
                pairs[a["id"], b["id"]] = pair
            else:
                borderline.append(pair)
        if left_name == "train":
            for a, b, score in _similar_pairs(left, right, SAME_EVENT_THRESHOLD, mask_dates=True):
                if a["masked_shingles"] is None and b["masked_shingles"] is None:
                    continue
                key = a["id"], b["id"]
                if key not in pairs:
                    raw_score = jaccard(a["shingles"], b["shingles"])
                    pairs[key] = _pair(a, b, edge, raw_score, a["norm"] == b["norm"])
                pairs[key]["same_event"] = True
                pairs[key]["masked_jaccard"] = round(score, 4)
                counts["same_event"][edge] += 1
        flagged.extend(pairs.values())
    flagged_ids = {(pair["id_a"], pair["id_b"]) for pair in flagged}
    borderline = [pair for pair in borderline if (pair["id_a"], pair["id_b"]) not in flagged_ids]
    borderline.sort(key=lambda pair: pair["jaccard"], reverse=True)
    return {"flagged": flagged, "borderline": borderline[:15], "counts": counts}


def _similar_pairs(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    floor: float,
    *,
    mask_dates: bool = False,
) -> Iterator[tuple[dict[str, Any], dict[str, Any], float]]:
    """Stream pairs at or above the exact Jaccard prefix-filter floor."""

    def grams(item: dict[str, Any]) -> frozenset[int]:
        return (item["masked_shingles"] if mask_dates else None) or item["shingles"]

    document_frequency: Counter[int] = Counter()
    for item in chain(left, right):
        document_frequency.update(grams(item))

    def prefix(item: dict[str, Any]) -> list[int]:
        shingles = grams(item)
        ranked = sorted(shingles, key=lambda gram: (document_frequency[gram], gram))
        return ranked[: _prefix_length(len(ranked), floor)]

    index: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in right:
        for gram in prefix(item):
            index[gram].append(item)
    for item in left:
        candidates: dict[str, dict[str, Any]] = {}
        for gram in prefix(item):
            for other in index.get(gram, ()):
                candidates[other["id"]] = other
        for other in candidates.values():
            if mask_dates and item["numbers"] != other["numbers"]:
                continue
            score = jaccard(grams(item), grams(other))
            if score >= floor:
                yield item, other, score


def _pair(left: dict[str, Any], right: dict[str, Any], edge: str, score: float, exact: bool) -> dict[str, Any]:
    return {
        "edge": edge,
        "id_a": left["id"],
        "split_a": left["split"],
        "id_b": right["id"],
        "split_b": right["split"],
        "jaccard": round(score, 4),
        "exact": exact,
        "same_event": False,
        "question_a": left["question"][:180],
        "question_b": right["question"][:180],
    }


def removal_ids(flagged: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    """Train ids that hit dev, test, or fresh, and dev ids that hit test."""
    drop_train: set[str] = set()
    drop_dev: set[str] = set()
    for pair in flagged:
        splits = {pair["split_a"]: pair["id_a"], pair["split_b"]: pair["id_b"]}
        if "train" in splits and any(name in splits for name in ("dev", "test", "fresh")):
            drop_train.add(splits["train"])
        if "dev" in splits and "test" in splits:
            drop_dev.add(splits["dev"])
    return drop_train, drop_dev


def apply_removals(
    groups: dict[str, list[dict[str, Any]]], drop_train: set[str], drop_dev: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Copy the groups without the offending train and dev rows."""
    cleaned = {name: list(rows) for name, rows in groups.items()}
    cleaned["train"] = [row for row in cleaned.get("train", ()) if row["id"] not in drop_train]
    cleaned["dev"] = [row for row in cleaned.get("dev", ()) if row["id"] not in drop_dev]
    return cleaned


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL split. Missing file is an error."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number} is not an object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically replace a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, path)


def _saved_evidence(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {
        row["id"]: {key: row[key] for key in ("evidence", "evidence_attempted") if key in row}
        for row in load_jsonl(path)
        if row.get("evidence_attempted") or row.get("evidence")
    }


def _restore_evidence(rows: list[dict[str, Any]], saved: dict[str, dict[str, Any]]) -> None:
    for row in rows:
        if row["id"] in saved:
            row.update(saved[row["id"]])


def write_train_rl(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Write the recent training subset, preferring rows with a completed evidence attempt."""
    selected = sorted(
        rows,
        key=lambda row: (row.get("evidence_attempted", False), row["forecast_due_date"], row["id"]),
        reverse=True,
    )[:TRAIN_RL_TARGET]
    write_jsonl(SPLITS_DIR / "train_rl.jsonl", _sort_rows(selected))
    return {
        **date_range(selected),
        "label_counts": dict(Counter(row["label"] for row in selected)),
        "evidence_attempted": sum(bool(row.get("evidence_attempted")) for row in selected),
        "with_evidence": sum(bool(row.get("evidence")) for row in selected),
    }


def date_range(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count and forecast-due range of one split."""
    if not rows:
        return {"count": 0, "forecast_due_min": None, "forecast_due_max": None}
    dates = [row["forecast_due_date"] for row in rows]
    resolved = [row["resolution_date"] for row in rows if row.get("resolution_date")]
    return {
        "count": len(rows),
        "forecast_due_min": min(dates),
        "forecast_due_max": max(dates),
        "resolution_min": min(resolved) if resolved else None,
        "resolution_max": max(resolved) if resolved else None,
    }


def temporal_order_ok(groups: Mapping[str, list[dict[str, Any]]]) -> bool:
    """Train due dates precede dev, and dev due dates precede test."""
    train, dev, test = groups.get("train") or [], groups.get("dev") or [], groups.get("test") or []
    if not train or not dev or not test:
        return False
    return max(row["forecast_due_date"] for row in train) < min(row["forecast_due_date"] for row in dev) and max(
        row["forecast_due_date"] for row in dev
    ) < min(row["forecast_due_date"] for row in test)


def load_release() -> list[dict[str, Any]]:
    """Download the pinned release and normalize every row."""
    dataset = load_dataset(DATASET_ID, revision=DATASET_REVISION)
    if len(dataset["train"]) != RELEASE_TRAIN_COUNT or len(dataset["test"]) != RELEASE_TEST_COUNT:
        raise ValueError(f"pinned release must contain {RELEASE_TRAIN_COUNT} train and {RELEASE_TEST_COUNT} test rows")
    rows = [release_row(row, "train") for row in dataset["train"]]
    rows.extend(release_row(row, "test") for row in dataset["test"])
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("release sample_id values are not unique")
    return rows


def _example(pair: dict[str, Any]) -> dict[str, Any]:
    return {
        "edge": pair["edge"],
        "jaccard": pair["jaccard"],
        "exact": pair["exact"],
        "question_a": pair["question_a"],
        "same_event": pair["same_event"],
        "masked_jaccard": pair.get("masked_jaccard"),
        "question_b": pair["question_b"],
    }


def build_audit_document(
    before: dict[str, Any],
    after_counts: dict[str, dict[str, int]],
    groups: Mapping[str, list[dict[str, Any]]],
    holdout: list[dict[str, Any]],
    drop_train: set[str],
    drop_dev: set[str],
    threshold: float,
) -> dict[str, Any]:
    """Audit record: counts before and after removal, method, ranges, temporal order."""
    return {
        "dataset_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "method": {
            "exact": "NFKC casefold, non-alphanumeric collapsed, on question text",
            "near_duplicate": (
                f"character {SHINGLE_WIDTH}-gram Jaccard, prefix-filtered at {PAIR_FLOOR}, "
                "confirmed by exact set intersection"
            ),
            "threshold": threshold,
            "pair_floor": PAIR_FLOOR,
            "justification": JUSTIFICATION,
            "same_event": {
                "method": (
                    "Mask calendar dates and years; require equal surviving digit runs and "
                    "character 5-gram Jaccard at or above the threshold on the masked question."
                ),
                "threshold": SAME_EVENT_THRESHOLD,
                "comparisons": [f"{left}_{right}" for left, right in COMPARISONS if left == "train"],
                "justification": (
                    "At 0.80 the astronaut and divorce deadline variants both match. "
                    "Distinct India trade deals with the UK versus US scored 0.7981; "
                    "retaining non-date numbers prevents merging different exchange-rate strikes."
                ),
                "overlaps_exact_and_near": True,
            },
        },
        "counts_before": before["counts"],
        "counts_after": after_counts,
        "removed_train_count": len(drop_train),
        "removed_dev_count": len(drop_dev),
        "removed_train_ids": sorted(drop_train),
        "removed_dev_ids": sorted(drop_dev),
        "temporal_holdout": {
            "reason": (
                "forecast_due_date is not strictly before the test horizon, so the row "
                "cannot sit in dev, and placing it in train would sort it after dev"
            ),
            "count": len(holdout),
            **date_range(holdout),
            "ids": [row["id"] for row in holdout],
        },
        "date_ranges": {name: date_range(rows) for name, rows in groups.items()},
        "temporal_order_ok": temporal_order_ok(groups),
        "removed_examples": [_example(pair) for pair in before["flagged"][:20]],
        "same_event_examples": [
            _example(pair)
            for pair in sorted(
                (pair for pair in before["flagged"] if pair["same_event"]),
                key=lambda pair: (pair["exact"], pair["jaccard"]),
            )[:20]
        ],
        "borderline_kept_examples": [_example(pair) for pair in before["borderline"][:12]],
    }


def write_audit(document: dict[str, Any], path: Path = AUDIT_PATH) -> None:
    """Atomically write the contamination audit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def materialize(threshold: float = NEAR_DUPLICATE_THRESHOLD) -> dict[str, Any]:
    """Write closed-book train/dev/test and an audit whose after-counts are zero."""
    release = load_release()
    train, dev, test, holdout = assign_splits(release)
    for name, rows in (("train", train), ("dev", dev), ("test", test)):
        _restore_evidence(rows, _saved_evidence(SPLITS_DIR / f"{name}.jsonl"))
    fresh = load_jsonl(SPLITS_DIR / "fresh.jsonl") if (SPLITS_DIR / "fresh.jsonl").is_file() else []
    before = find_contamination([*train, *dev, *test, *fresh], threshold=threshold)
    drop_train, drop_dev = removal_ids(before["flagged"])
    groups = apply_removals({"train": train, "dev": dev, "test": test, "fresh": fresh}, drop_train, drop_dev)
    after = find_contamination(
        [*groups["train"], *groups["dev"], *groups["test"], *groups["fresh"]], threshold=threshold
    )
    if any(count for edges in after["counts"].values() for count in edges.values()):
        raise ValueError(f"contamination remains after removal: {after['counts']}")
    for name in ("train", "dev", "test"):
        write_jsonl(SPLITS_DIR / f"{name}.jsonl", groups[name])
    document = build_audit_document(before, after["counts"], groups, holdout, drop_train, drop_dev, threshold)
    accounted = (
        document["date_ranges"]["train"]["count"]
        + document["date_ranges"]["dev"]["count"]
        + len(holdout)
        + len(drop_train)
        + len(drop_dev)
    )
    if accounted != RELEASE_TRAIN_COUNT:
        raise ValueError(f"train rows do not add up: {accounted} != {RELEASE_TRAIN_COUNT}")
    if document["date_ranges"]["test"]["count"] != RELEASE_TEST_COUNT:
        raise ValueError("test split lost a released row")
    document["train_rl"] = write_train_rl(groups["train"])
    write_audit(document)
    READY_CLOSED_BOOK.touch()
    logger.info(
        "splits train=%s dev=%s test=%s holdout=%s removed_train=%s removed_dev=%s",
        document["date_ranges"]["train"]["count"],
        document["date_ranges"]["dev"]["count"],
        document["date_ranges"]["test"]["count"],
        len(holdout),
        len(drop_train),
        len(drop_dev),
    )
    return document


def audit_files(
    eval_path: Path | None = None,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
    apply: bool = False,
) -> dict[str, Any]:
    """Audit the written splits, plus an optional eval file treated as its `split` field or as fresh.

    With `apply`, offending train rows (and dev rows that hit test) are removed and the audit is rewritten.
    """
    groups = {
        name: load_jsonl(SPLITS_DIR / f"{name}.jsonl")
        for name in ("train", "dev", "test", "fresh")
        if (SPLITS_DIR / f"{name}.jsonl").is_file()
    }
    if "train" not in groups:
        raise ValueError("train split is missing; run materialize first")
    if eval_path is not None:
        extra = load_jsonl(eval_path)
        for row in extra:
            row.setdefault("split", "fresh")
        groups["fresh"] = extra
    found = find_contamination(
        [row for rows in groups.values() for row in rows],
        threshold=threshold,
    )
    if apply:
        drop_train, drop_dev = removal_ids(found["flagged"])
        groups = apply_removals(groups, drop_train, drop_dev)
        for name, rows in groups.items():
            write_jsonl(SPLITS_DIR / f"{name}.jsonl", rows)
        after = find_contamination([row for rows in groups.values() for row in rows], threshold=threshold)
        if any(count for edges in after["counts"].values() for count in edges.values()):
            raise ValueError(f"contamination remains after removal: {after['counts']}")
        previous = json.loads(AUDIT_PATH.read_text(encoding="utf-8")) if AUDIT_PATH.is_file() else {}
        document = build_audit_document(found, after["counts"], groups, [], drop_train, drop_dev, threshold)
        if previous.get("temporal_holdout"):
            document["temporal_holdout"] = previous["temporal_holdout"]
        document["train_rl"] = write_train_rl(groups["train"])
        write_audit(document)
        return document
    return {
        "counts": found["counts"],
        "flagged": len(found["flagged"]),
        "temporal_order_ok": temporal_order_ok(groups),
    }


def main(argv: list[str] | None = None) -> None:
    """`materialize` writes the closed-book splits. `audit` reruns the comparison on any eval file."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(prog="python -m forecasting.data")
    subparsers = parser.add_subparsers(dest="command", required=True)
    materialize_parser = subparsers.add_parser("materialize")
    materialize_parser.add_argument("--threshold", type=float, default=NEAR_DUPLICATE_THRESHOLD)
    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--eval", dest="eval_path", type=Path)
    audit_parser.add_argument("--threshold", type=float, default=NEAR_DUPLICATE_THRESHOLD)
    audit_parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "materialize":
        materialize(threshold=args.threshold)
        return
    report = audit_files(eval_path=args.eval_path, threshold=args.threshold, apply=args.apply)
    logger.info(json.dumps(report if "counts_before" not in report else report["counts_after"], sort_keys=True))


if __name__ == "__main__":
    main()
