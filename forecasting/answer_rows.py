"""On-policy full-trajectory offline-GRPO rows, and the audit they must pass before training.

``questions`` picks a label-balanced cohort and writes one sampling item per question; :mod:`forecasting.answer_sampling`
samples G whole episodes for each, from the question to the final answer. ``build`` writes one row per question, its
completions the G episodes' messages (assistant turns, tool replies and any final-answer nudge, of which the trainer
learns only the assistant turns), with the main and permuted rows and the audit, failing when a gate does not hold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from forecasting import agent, generate, prompts, rewards, scoring, search_env
from forecasting.data import jaccard, normalize_text, shingles

logger = logging.getLogger(__name__)

LABEL_MEAN_BOUNDS = (0.48, 0.52)
MIN_ANSWER_RATE = 0.85
# Below this an answer turn is a reflex, not deliberation over what the tools returned.
MIN_REASONING_TOKENS = 250
REASONING_SAMPLES = 5
# A forecast at least this sure of the wrong side is a confident miss.
HI_WRONG_CONFIDENCE = 0.85
_TOOL_DATE = re.compile(r"(?:^\[[^\]]+\] |^Published: )(\d{4}-\d{2}-\d{2})", re.MULTILINE)


def _unit(item_id: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}\n{item_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def select_cohort(rows: list[dict[str, Any]], count: int, exclude: set[str], salt: str) -> list[dict[str, Any]]:
    """``count`` rows outside ``exclude`` with equal YES and NO inside every source, the lowest ``salt`` hashes of
    each source and label. Sources share ``count`` evenly, the first ones alphabetically taking the remainder."""
    cells: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})
    for row in rows:
        if row["id"] not in exclude:
            cells[row["source"]][generate.coerce_label(row["label"])].append(row)
    pairs, extra = divmod(count // 2, len(cells))
    chosen = []
    for index, source in enumerate(sorted(cells)):
        size = pairs + (index < extra)
        for label in (0, 1):
            ranked = sorted(cells[source][label], key=lambda row: (_unit(row["id"], salt), row["id"]))
            if len(ranked) < size:
                raise ValueError(f"{source} label {label} has {len(ranked)} rows left, needs {size}")
            chosen.extend(ranked[:size])
    return chosen


def question_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One sampling item per question: its prompt in the paraphrase its id fixes, and the safety ceilings."""
    return [
        {
            "id": row["id"],
            "source": row["source"],
            "label": generate.coerce_label(row["label"]),
            "forecast_due_date": str(row["forecast_due_date"]),
            "docs": row.get("docs") or [],
            "messages": prompts.build_search_messages(row, prompts.training_variant(row["id"])),
            "budget": {"tool_turns": search_env.MAX_TOOL_TURNS, "calls": agent.MAX_CALLS},
        }
        for row in rows
    ]


def item_rewards(item: dict[str, Any], label: int) -> list[float]:
    """:func:`rewards.search_reward` of each whole episode: its forecast, whether a safety ceiling forced it, and
    its calls."""
    return [
        rewards.search_reward(
            scoring.extract_probability(episode["content"]),
            label,
            forced=episode["forced"],
            total_calls=episode["tool_calls"],
        )
        for episode in item["episodes"]
    ]


def keeps(item: dict[str, Any], max_prompt_tokens: int = 0) -> bool:
    """Keep groups whose question prompt the trainer does not truncate."""
    return not max_prompt_tokens or item["episodes"][0]["turns"][0]["prompt_tokens"] <= max_prompt_tokens


def kept_items(items: list[dict[str, Any]], max_prompt_tokens: int = 0) -> list[dict[str, Any]]:
    """The items :func:`keeps` passes, trimmed to equal YES and NO inside every source: the commoner label gives up
    its highest-hash items."""
    cells: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})
    for item in items:
        if keeps(item, max_prompt_tokens):
            cells[item["source"]][generate.coerce_label(item["label"])].append(item)
    chosen = set()
    for labels in cells.values():
        size = min(len(labels[0]), len(labels[1]))
        for bucket in labels.values():
            ranked = sorted(bucket, key=lambda item: (_unit(item["id"], "balance"), item["id"]))
            chosen.update(item["id"] for item in ranked[:size])
    return [item for item in items if item["id"] in chosen]


def training_rows(
    items: list[dict[str, Any]], shuffle_outcomes_seed: int | None = None, max_prompt_tokens: int = 0
) -> list[dict[str, Any]]:
    """One offline-GRPO row per :func:`kept_items` item: the question as the prompt, each episode's messages as one
    multi-turn completion, and :func:`item_rewards`. ``shuffle_outcomes_seed`` permutes the labels across the kept
    items, so both arms train on the same groups."""
    kept = kept_items(items, max_prompt_tokens)
    labels = [generate.coerce_label(item["label"]) for item in kept]
    if shuffle_outcomes_seed is not None:
        labels = rewards.permute_labels(labels, shuffle_outcomes_seed)
    rows = []
    for item, label in zip(kept, labels, strict=True):
        rows.append(
            {
                "prompt": item["messages"],
                "completions": [episode["messages"] for episode in item["episodes"]],
                "rewards": item_rewards(item, label),
                "reasoning_effort": prompts.REASONING_EFFORT,
                "tools": agent.TOOLS_JSON,
            }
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
    """Ids whose episodes show a page dated on or after the question's due date."""
    leaked = []
    for item in items:
        if any(
            match.group(1) >= item["forecast_due_date"]
            for episode in item["episodes"]
            for message in episode["messages"]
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
    counts: dict[str, Counter[int]] = defaultdict(Counter)
    for row in rows:
        counts[row["source"]][generate.coerce_label(row["label"])] += 1
    return {source: labels[1] / labels.total() for source, labels in sorted(counts.items())}


def _mismatched(items: list[dict[str, Any]], train: list[dict[str, Any]]) -> list[str]:
    train_by_id = {row["id"]: row for row in train}
    seen = Counter(item["id"] for item in items)
    return sorted(
        item["id"]
        for item in items
        if seen[item["id"]] > 1
        or (row := train_by_id.get(item["id"])) is None
        or item["source"] != row["source"]
        or generate.coerce_label(item["label"]) != generate.coerce_label(row["label"])
        or item["forecast_due_date"] != str(row["forecast_due_date"])
    )


def audit(
    items: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    train: list[dict[str, Any]],
    dev: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
    threshold: float,
    max_prompt_tokens: int = 0,
) -> dict[str, Any]:
    """Answer coverage, reasoning length, label balance, cohort provenance, base scores and train/eval separation
    of the sampled ``items`` and the ``rows`` built from them; ``failures`` lists every gate that does not hold."""
    kept = kept_items(items, max_prompt_tokens)
    kept_ids = {item["id"] for item in kept}
    trained = [row for row in train if row["id"] in kept_ids]
    finals = [completion[-1] for row in rows for completion in row["completions"]]
    probabilities = []
    labels = []
    for item in items:
        label = generate.coerce_label(item["label"])
        for episode in item["episodes"]:
            probabilities.append(scoring.extract_probability(episode["content"]))
            labels.append(label)
    episodes = [episode for item in kept for episode in item["episodes"]]
    answer_reasoning = [episode["answer_reasoning_tokens"] for episode in episodes]
    train_range, dev_range, fresh_range = (_resolution_range(split) for split in (train, dev, fresh))
    samples = sorted(episodes, key=lambda episode: _unit(episode["reasoning_content"] or "", "sample"))
    report = {
        "items": len(items),
        "rows": len(rows),
        "episodes": len(episodes),
        "mismatched_ids": _mismatched(items, train),
        "answer_rate": sum(
            final["role"] == "assistant"
            and not final.get("tool_calls")
            and scoring.extract_probability(final.get("content") or "") is not None
            for final in finals
        )
        / max(1, len(finals)),
        "voluntary_stop_rate": sum(not episode["forced"] for episode in episodes) / max(1, len(episodes)),
        "stops": dict(Counter(episode["stop"] for episode in episodes)),
        "turns_mean": sum(len(episode["turns"]) for episode in episodes) / max(1, len(episodes)),
        "tool_calls_mean": sum(episode["tool_calls"] for episode in episodes) / max(1, len(episodes)),
        "context_tokens": generate.percentiles([float(episode["context_tokens"]) for episode in episodes] or [0.0]),
        "reasoning_tokens_mean": sum(answer_reasoning) / max(1, len(answer_reasoning)),
        "reasoning_tokens": generate.percentiles([float(value) for value in answer_reasoning] or [0.0]),
        "kept_y_mean_by_source": _source_label_means(kept),
        "base_brier": scoring.brier(probabilities, labels),
        "base_hi_wrong": hi_wrong_rate(probabilities, labels),
        "base_p_mean": sum(p for p in probabilities if p is not None)
        / max(1, sum(p is not None for p in probabilities)),
        "base_malformed_rate": scoring.malformed_rate(probabilities),
        "degenerate_rows": sum(max(row["rewards"]) == min(row["rewards"]) for row in rows),
        "leaked_episodes": leaked_dates(items),
        "resolution_ranges": {"train": train_range, "dev": dev_range, "fresh": fresh_range},
        "fresh_overlap": fresh_overlap(trained + dev, fresh, threshold),
        "reasoning_samples": [episode["reasoning_content"] for episode in samples[:REASONING_SAMPLES]],
    }
    failures = []
    if report["answer_rate"] < MIN_ANSWER_RATE:
        failures.append(f"answer_rate={report['answer_rate']:.4f} below {MIN_ANSWER_RATE}")
    if report["reasoning_tokens_mean"] < MIN_REASONING_TOKENS:
        failures.append(f"reasoning_tokens_mean={report['reasoning_tokens_mean']:.0f} below {MIN_REASONING_TOKENS}")
    low, high = LABEL_MEAN_BOUNDS
    sources = {row["source"] for row in train}
    for source in sorted(sources - report["kept_y_mean_by_source"].keys()):
        failures.append(f"source {source} has no surviving items")
    for source, value in report["kept_y_mean_by_source"].items():
        if not low <= value <= high:
            failures.append(f"kept_y_mean_by_source[{source}]={value:.4f} outside [{low}, {high}]")
    if report["mismatched_ids"]:
        failures.append(f"{len(report['mismatched_ids'])} sampled items do not match one train row")
    if report["leaked_episodes"]:
        failures.append(f"{len(report['leaked_episodes'])} episodes show a page dated on or after the due date")
    if not train_range[1] < dev_range[0] <= dev_range[1] < fresh_range[0]:
        failures.append(f"resolution ranges overlap: {report['resolution_ranges']}")
    if report["fresh_overlap"]:
        failures.append(f"{len(report['fresh_overlap'])} questions overlap fresh")
    report["failures"] = failures
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    questions = commands.add_parser("questions", help="pick a balanced cohort and write its sampling items")
    questions.add_argument("--data", type=Path, required=True)
    questions.add_argument("--count", type=int, required=True)
    questions.add_argument("--exclude", type=Path, nargs="*", default=[], help="item files of earlier rounds")
    questions.add_argument("--salt", default="r6-cohort")
    questions.add_argument("--out", type=Path, required=True)
    build = commands.add_parser("build", help="write the main and permuted rows and the audit")
    build.add_argument("--sampled", type=Path, required=True)
    build.add_argument("--train", type=Path, required=True)
    build.add_argument("--dev", type=Path, required=True)
    build.add_argument("--fresh", type=Path, required=True)
    build.add_argument("--main-out", type=Path, required=True)
    build.add_argument("--permuted-out", type=Path, required=True)
    build.add_argument("--audit-out", type=Path, required=True)
    build.add_argument("--shuffle-seed", type=int, default=0)
    build.add_argument("--max-prompt-tokens", type=int, default=2048)
    build.add_argument("--overlap-threshold", type=float, default=0.5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.command == "questions":
        exclude = {item["id"] for path in args.exclude for item in generate.read_jsonl(path)}
        items = question_items(select_cohort(generate.read_jsonl(args.data), args.count, exclude, args.salt))
        generate.write_jsonl(args.out, items)
        sys.stdout.write(json.dumps({"items": len(items), "y_mean_by_source": _source_label_means(items)}) + "\n")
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
    samples = report.pop("reasoning_samples")
    sys.stdout.write(json.dumps(report) + "\n")
    for index, sample in enumerate(samples, start=1):
        sys.stdout.write(f"\n--- final-turn reasoning {index} ---\n{sample}\n")
    if report["failures"]:
        raise SystemExit("audit failed:\n" + "\n".join(report["failures"]))
    generate.write_jsonl(args.main_out, main_rows)
    generate.write_jsonl(args.permuted_out, permuted_rows)


if __name__ == "__main__":
    main()
