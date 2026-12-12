"""Answer-rich offline-GRPO rows: G final answers after a fixed archive-tool history, and the audit they must pass.

``prefixes`` writes each question's tool history (a search, then the top articles opened) from the archive;
:mod:`forecasting.answer_sampling` samples G episodes per question from it; ``build`` writes the main and permuted rows
and the audit, failing when a gate does not hold. Most questions end in a forced answer turn, so every completion is
an answer; the rest keep one tool turn, so their completions choose between answering and searching on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from typing import Any

from forecasting import agent, generate, prompts, rewards, scoring, search_env
from forecasting.corpus import keyword_query
from forecasting.data import jaccard, normalize_text, shingles
from forecasting.news_archive import NewsArchive

logger = logging.getLogger(__name__)

THIN_SHARE = 0.15
VOLUNTARY_SHARE = 0.20
SEARCH_TOP_K = search_env.MAX_TOP_K
THIN_TOP_K = 2
MIN_OPENED = 2
MIN_REASONING_RATE = 0.95
LABEL_MEAN_BOUNDS = (0.48, 0.52)
# A forecast at least this sure of the wrong side is a confident miss.
HI_WRONG_CONFIDENCE = 0.85
SEARCH_REASONING = "We need recent news bearing on this question before forecasting. Let's search the archive."
OPEN_REASONING = "Some of these look relevant. Let's open the most relevant articles."
GATES = {
    "answer_completion_rate": (0.80, None),
    "train_y_mean": LABEL_MEAN_BOUNDS,
    "base_hi_wrong": (0.11, None),
    "base_brier": (0.21, None),
}
_TOOL_DATE = re.compile(r"(?:^\d+\. \[[^\]]+\] |^Published: )(\d{4}-\d{2}-\d{2})", re.MULTILINE)


def _unit(item_id: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}\n{item_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _call(index: int, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"id": f"call_{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _tool_turn(archive: search_env.SearchArchive, reasoning: str, calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    replies = [
        {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": search_env.run_tool(archive, call["function"]["name"], call["function"]["arguments"]),
        }
        for call in calls
    ]
    return [{"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": calls}, *replies]


def tool_prefix(row: dict[str, Any], archive: search_env.SearchArchive) -> dict[str, Any]:
    """The question's tool history: one narrow search for thin items, otherwise a search and opening its top hits."""
    query = keyword_query(str(row["question"]))
    thin = _unit(row["id"], "thin") < THIN_SHARE
    top_k = THIN_TOP_K if thin else SEARCH_TOP_K
    messages = _tool_turn(archive, SEARCH_REASONING, [_call(1, "search_archive", {"query": query, "top_k": top_k})])
    hits = archive.search(query, top_k)
    opened = 0 if thin else min(len(hits), MIN_OPENED + (_unit(row["id"], "opens") < 0.5))
    if opened:
        calls = [
            _call(2 + index, "open_article", {"doc_id": hit["doc_id"]}) for index, hit in enumerate(hits[:opened])
        ]
        messages += _tool_turn(archive, OPEN_REASONING, calls)
    return {
        "messages": messages,
        "thin": thin or not hits,
        "hits": len(hits),
        "opened": opened,
        "calls": 1 + opened,
        "tool_turns": 1 + bool(opened),
    }


def build_items(rows: list[dict[str, Any]], news: NewsArchive | None) -> list[dict[str, Any]]:
    """Build sampling items, giving 20% of the cohort one optional tool turn after opening enough articles."""
    items = []
    for row in rows:
        prefix = tool_prefix(row, search_env.build_archive(row, news))
        items.append(
            {
                "id": row["id"],
                "source": row["source"],
                "label": generate.coerce_label(row["label"]),
                "forecast_due_date": str(row["forecast_due_date"]),
                "docs": row.get("docs") or [],
                "messages": prompts.build_search_messages(row, search_env.MAX_TOOL_TURNS) + prefix["messages"],
                **{key: prefix[key] for key in ("thin", "hits", "opened", "calls")},
            }
        )
    eligible = sorted(
        (item["id"] for item in items if item["opened"] >= MIN_OPENED),
        key=lambda item_id: (_unit(item_id, "voluntary"), item_id),
    )
    target = round(len(items) * VOLUNTARY_SHARE)
    if len(eligible) < target:
        raise ValueError(
            f"20% voluntary mix needs {target} items with at least {MIN_OPENED} opened articles; "
            f"only {len(eligible)} qualify"
        )
    voluntary_ids = set(eligible[:target])
    for item in items:
        voluntary = item["id"] in voluntary_ids
        item["kind"] = "voluntary" if voluntary else "forced"
        item["budget"] = {"tool_turns": int(voluntary), "calls": agent.MAX_CALLS - item["calls"] if voluntary else 0}
    return items


def _answered(episode: dict[str, Any]) -> bool:
    return episode["tool_calls"] == 0


def _has_reasoning(message: dict[str, Any]) -> bool:
    return bool((message.get("reasoning_content") or "").strip())


def item_rewards(item: dict[str, Any], label: int) -> list[float]:
    """Per episode: a forced item's forecast score alone, as its answer turn was never the model's choice; a
    voluntary item's :func:`rewards.search_reward` of the whole trajectory, with the history's calls."""
    out = []
    for episode in item["episodes"]:
        probability = scoring.extract_probability(episode["content"])
        if item["kind"] == "forced":
            out.append(rewards.search_reward(probability, label, forced=False, total_calls=0))
        else:
            total = item["calls"] + episode["tool_calls"]
            out.append(rewards.search_reward(probability, label, forced=episode["forced"], total_calls=total))
    return out


def keeps(item: dict[str, Any], max_prompt_tokens: int = 0) -> bool:
    """Keep groups with an answer and a prompt the trainer does not truncate."""
    if max_prompt_tokens and item["episodes"][0]["turns"][0]["prompt_tokens"] > max_prompt_tokens:
        return False
    return item["kind"] == "forced" or any(_answered(episode) for episode in item["episodes"])


def training_rows(
    items: list[dict[str, Any]], shuffle_outcomes_seed: int | None = None, max_prompt_tokens: int = 0
) -> list[dict[str, Any]]:
    """One offline-GRPO row per kept item: its first turn after the history (behind the final-answer nudge for a
    forced item) and :func:`item_rewards`. ``shuffle_outcomes_seed`` permutes the labels across items first; a group
    whose prompt passes a nonzero ``max_prompt_tokens`` is left out, as the trainer would cut it."""
    labels = [generate.coerce_label(item["label"]) for item in items]
    if shuffle_outcomes_seed is not None:
        labels = rewards.permute_labels(labels, shuffle_outcomes_seed)
    rows = []
    for item, label in zip(items, labels, strict=True):
        if not keeps(item, max_prompt_tokens):
            continue
        heads, completions = zip(*(agent.first_answer_turn(episode) for episode in item["episodes"]), strict=True)
        rows.append(
            {
                "prompt": [*item["messages"], *heads[0]],
                "completions": [[completion] for completion in completions],
                "rewards": item_rewards(item, label),
                "reasoning_effort": prompts.REASONING_EFFORT,
                "tools": agent.TOOLS_JSON,
            }
        )
    return rows


def sft_rows(items: list[dict[str, Any]], max_prompt_tokens: int = 0) -> list[dict[str, Any]]:
    """Choose a valid, reasoned immediate answer by forecast reward and match labels within each source."""
    chosen: dict[str, dict[int, list[tuple[dict[str, Any], dict[str, Any]]]]] = defaultdict(lambda: {0: [], 1: []})
    for item in items:
        label = generate.coerce_label(item["label"])
        scored = (
            (rewards.search_reward(probability, label, forced=False, total_calls=0), episode)
            for episode in item["episodes"]
            if _answered(episode)
            and (not max_prompt_tokens or episode["turns"][0]["prompt_tokens"] <= max_prompt_tokens)
            and _has_reasoning(agent.first_answer_turn(episode)[1])
            and (probability := scoring.extract_probability(episode["content"])) is not None
            and abs(probability - label) < HI_WRONG_CONFIDENCE
        )
        winner = max(scored, key=lambda pair: pair[0], default=None)
        if winner is not None:
            chosen[item["source"]][label].append((item, winner[1]))
    rows = []
    for source in sorted(chosen):
        negatives, positives = chosen[source][0], chosen[source][1]
        size = min(len(negatives), len(positives))
        if not size:
            continue
        for bucket in (negatives, positives):
            preferred = sorted(bucket, key=lambda pair: (pair[0]["kind"] != "voluntary", pair[0]["id"]))
            rows.extend(
                {
                    "messages": [*item["messages"], *episode["messages"]],
                    "reasoning_effort": prompts.REASONING_EFFORT,
                    "tools": agent.TOOLS_JSON,
                }
                for item, episode in preferred[:size]
            )
    return rows


def hi_wrong_rate(probabilities: list[float | None], labels: list[int]) -> float:
    """Share of forecasts at least :data:`HI_WRONG_CONFIDENCE` sure of the side that did not happen; a missing
    forecast is not one."""
    misses = sum(
        p is not None and abs(p - y) >= HI_WRONG_CONFIDENCE for p, y in zip(probabilities, labels, strict=True)
    )
    return misses / len(labels)


def leaked_dates(items: list[dict[str, Any]]) -> list[str]:
    """Ids whose history shows an article dated on or after the question's due date."""
    leaked = []
    for item in items:
        history = chain(item["messages"], *(episode["messages"] for episode in item.get("episodes", ())))
        if any(
            match.group(1) >= item["forecast_due_date"]
            for message in history
            if message["role"] == "tool"
            for match in _TOOL_DATE.finditer(message["content"])
        ):
            leaked.append(item["id"])
    return leaked


def fresh_overlap(rows: list[dict[str, Any]], fresh: list[dict[str, Any]], threshold: float) -> list[str]:
    """Ids of ``rows`` whose question matches a fresh question exactly once normalized, or reaches ``threshold``
    shingle Jaccard."""
    fresh_texts = [normalize_text(str(row["question"])) for row in fresh]
    fresh_shingles = [shingles(text) for text in fresh_texts]
    exact = set(fresh_texts)
    hits = []
    for row in rows:
        text = normalize_text(str(row["question"]))
        own = shingles(text)
        if text in exact or any(jaccard(own, other) >= threshold for other in fresh_shingles):
            hits.append(row["id"])
    return hits


def _resolution_range(rows: list[dict[str, Any]]) -> tuple[str, str]:
    dates = sorted(str(row["resolution_date"]) for row in rows)
    return dates[0], dates[-1]


def _source_label_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    counts = defaultdict(Counter)
    for row in rows:
        source = row.get("source")
        if isinstance(source, str) and source.strip():
            counts[source][generate.coerce_label(row["label"])] += 1
    return {source: labels[1] / labels.total() for source, labels in sorted(counts.items())}


def _sampled_provenance(items: list[dict[str, Any]], train: list[dict[str, Any]]) -> dict[str, list[str]]:
    train_by_id = {row["id"]: row for row in train}
    train_counts = Counter(row["id"] for row in train)
    sampled_counts = Counter(item["id"] for item in items)
    return {
        "missing_ids": sorted(train_by_id.keys() - sampled_counts.keys()),
        "unexpected_ids": sorted(sampled_counts.keys() - train_by_id.keys()),
        "duplicate_train_ids": sorted(row_id for row_id, count in train_counts.items() if count > 1),
        "duplicate_sampled_ids": sorted(row_id for row_id, count in sampled_counts.items() if count > 1),
        "invalid_train_source_ids": sorted(
            row["id"] for row in train if not isinstance(row.get("source"), str) or not row["source"].strip()
        ),
        "mismatched_ids": sorted(
            item["id"]
            for item in items
            if (row := train_by_id.get(item["id"])) is not None
            and (
                item.get("source") != row.get("source")
                or generate.coerce_label(item["label"]) != generate.coerce_label(row["label"])
                or item["forecast_due_date"] != str(row["forecast_due_date"])
            )
        ),
    }


def audit(
    items: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    train: list[dict[str, Any]],
    dev: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
    threshold: float,
    max_prompt_tokens: int = 0,
) -> dict[str, Any]:
    """Check trained completion coverage, cohort provenance, label balance, base scores, and train/eval separation."""
    completions = [completion[0] for row in rows for completion in row["completions"]]
    probabilities = []
    labels = []
    for item in items:
        label = generate.coerce_label(item["label"])
        for episode in item["episodes"]:
            probabilities.append(scoring.extract_probability(episode["content"]))
            labels.append(label)
    train_range, dev_range, fresh_range = (_resolution_range(split) for split in (train, dev, fresh))
    by_kind = Counter(item["kind"] for item in items)
    kept_items = [item for item in items if keeps(item, max_prompt_tokens)]
    kept_y_mean_by_source = _source_label_means(kept_items)
    train_y_mean_by_source = _source_label_means(train)
    voluntary = [item for item in items if item["kind"] == "voluntary"]
    report = {
        "items": len(items),
        "rows": len(rows),
        "kinds": dict(by_kind),
        "kept_kinds": dict(Counter(item["kind"] for item in kept_items)),
        "sampled_provenance": _sampled_provenance(items, train),
        "voluntary_mixed": sum(
            any(map(_answered, item["episodes"])) and not all(map(_answered, item["episodes"])) for item in voluntary
        ),
        "voluntary_all_answered": sum(all(map(_answered, item["episodes"])) for item in voluntary),
        "thin_rate": sum(item["thin"] for item in items) / len(items),
        "answer_completion_rate": sum(
            not completion.get("tool_calls")
            and scoring.extract_probability(completion.get("content") or "") is not None
            for completion in completions
        )
        / max(1, len(completions)),
        "reasoning_rate": sum(map(_has_reasoning, completions)) / max(1, len(completions)),
        "train_y_mean": sum(generate.coerce_label(row["label"]) for row in train) / len(train),
        "train_y_mean_by_source": train_y_mean_by_source,
        "kept_y_mean_by_source": {source: kept_y_mean_by_source.get(source) for source in train_y_mean_by_source},
        "base_brier": scoring.brier(probabilities, labels),
        "base_hi_wrong": hi_wrong_rate(probabilities, labels),
        "base_p_mean": sum(p for p in probabilities if p is not None)
        / max(1, sum(p is not None for p in probabilities)),
        "base_malformed_rate": scoring.malformed_rate(probabilities),
        "degenerate_rows": sum(max(row["rewards"]) == min(row["rewards"]) for row in rows),
        "leaked_histories": leaked_dates(items),
        "resolution_ranges": {"train": train_range, "dev": dev_range, "fresh": fresh_range},
        "fresh_overlap": fresh_overlap(train + dev, fresh, threshold),
    }
    failures = []
    for name, (low, high) in GATES.items():
        value = report[name]
        if value < low or (high is not None and value > high):
            failures.append(f"{name}={value:.4f} outside [{low}, {high if high is not None else 'inf'}]")
    if report["reasoning_rate"] <= MIN_REASONING_RATE:
        failures.append(f"reasoning_rate={report['reasoning_rate']:.6f} must exceed {MIN_REASONING_RATE}")
    low, high = LABEL_MEAN_BOUNDS
    for key in ("train_y_mean_by_source", "kept_y_mean_by_source"):
        for source, value in report[key].items():
            if value is None:
                failures.append(f"{key}[{source}] has no surviving items")
            elif not low <= value <= high:
                failures.append(f"{key}[{source}]={value:.4f} outside [{low}, {high}]")
    for issue, ids in report["sampled_provenance"].items():
        if ids:
            failures.append(f"sampled provenance: {issue} ({len(ids)}): {', '.join(ids[:5])}")
    if report["leaked_histories"]:
        failures.append(f"{len(report['leaked_histories'])} histories show an article dated on or after the due date")
    if not train_range[1] < dev_range[0] <= dev_range[1] < fresh_range[0]:
        failures.append(f"resolution ranges overlap: {report['resolution_ranges']}")
    if report["fresh_overlap"]:
        failures.append(f"{len(report['fresh_overlap'])} questions overlap fresh")
    report["failures"] = failures
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prefixes = commands.add_parser("prefixes", help="write each question's tool history and budget")
    prefixes.add_argument("--data", type=Path, required=True)
    prefixes.add_argument("--news-db", type=Path, required=True)
    prefixes.add_argument("--out", type=Path, required=True)
    build = commands.add_parser("build", help="write the main and permuted rows and the audit")
    build.add_argument("--sampled", type=Path, required=True)
    build.add_argument("--train", type=Path, required=True)
    build.add_argument("--dev", type=Path, required=True)
    build.add_argument("--fresh", type=Path, required=True)
    build.add_argument("--main-out", type=Path, required=True)
    build.add_argument("--permuted-out", type=Path, required=True)
    build.add_argument("--audit-out", type=Path, required=True)
    build.add_argument("--sft-out", type=Path, required=True)
    build.add_argument("--shuffle-seed", type=int, default=0)
    build.add_argument("--max-prompt-tokens", type=int, default=6144)
    build.add_argument("--overlap-threshold", type=float, default=0.5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.command == "prefixes":
        items = build_items(generate.read_jsonl(args.data), NewsArchive(args.news_db))
        generate.write_jsonl(args.out, items)
        summary = {
            "items": len(items),
            "kinds": dict(Counter(item["kind"] for item in items)),
            "thin_rate": sum(item["thin"] for item in items) / len(items),
            "no_hits": sum(item["hits"] == 0 for item in items),
            "opened_mean": sum(item["opened"] for item in items) / len(items),
        }
        sys.stdout.write(json.dumps(summary) + "\n")
        return
    items = generate.read_jsonl(args.sampled)
    main_rows = training_rows(items, max_prompt_tokens=args.max_prompt_tokens)
    permuted_rows = training_rows(items, args.shuffle_seed, args.max_prompt_tokens)
    report = audit(
        items,
        main_rows,
        generate.read_jsonl(args.train),
        generate.read_jsonl(args.dev),
        generate.read_jsonl(args.fresh),
        args.overlap_threshold,
        args.max_prompt_tokens,
    )
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({key: value for key, value in report.items() if key != "leaked_histories"}) + "\n")
    if report["failures"]:
        raise SystemExit("audit failed:\n" + "\n".join(report["failures"]))
    generate.write_jsonl(args.main_out, main_rows)
    generate.write_jsonl(args.permuted_out, permuted_rows)
    generate.write_jsonl(args.sft_out, sft_rows(items, args.max_prompt_tokens))


if __name__ == "__main__":
    main()
