"""R7 calibration pairs: offline-GRPO rows that teach the final answer turn to shrink an over-extreme raw forecast.

Each eligible episode (a tag-only ``<answer>P</answer>`` final turn whose reasoning's last number is P) gives one
row. Its prompt is the question with the episode's trailing whole tool exchanges, up to a token budget; its two
completions are the original final turn (reward 0) and the same reasoning followed by one calibration line and the
shrunk answer ``g(P)`` (reward 1), where ``logit g(p) = SLOPE * logit(clip(p)) + INTERCEPT``. Questions whose ids
hash lowest under ``--probe-salt`` are held out of the rows as replay-probe prefixes
(:mod:`forecasting.replay_probe`).

``python -m forecasting.calibration_rows --sampled S1 S2 ... --train T --exclude DEV FRESH ... --model M --out OUT``
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from forecasting import agent, generate, prompts
from forecasting.answer_rows import _unit

SLOPE = 0.5
INTERCEPT = 0.0
CLIP = (0.005, 0.995)
PROMPT_TOKEN_BUDGET = 10_000
PROBE_QUESTIONS = 150
_TAG_ONLY = re.compile(r"\s*<answer>\s*([0-9]*\.?[0-9]+)\s*</answer>\s*")
_NUMBER = re.compile(r"\d*\.\d+|\d+")
CALIBRATION_LINE = re.compile(
    r"Calibration check: raw (\d\.\d\d)\. My raw estimates run too extreme, so I shrink it: (\d\.\d\d)\."
)


def calibrate(p: float, slope: float = SLOPE, intercept: float = INTERCEPT) -> float:
    """``g(p)``: the clipped forecast's logit scaled by ``slope`` and moved by ``intercept``."""
    q = min(max(p, CLIP[0]), CLIP[1])
    z = slope * math.log(q / (1.0 - q)) + intercept
    return 1.0 / (1.0 + math.exp(-z))


def calibration_text(p: float, slope: float = SLOPE, intercept: float = INTERCEPT) -> str:
    """The final-turn content of the rewarded completion: the calibration line, then the mapped answer."""
    shrunk = calibrate(p, slope, intercept)
    return (
        f"Calibration check: raw {p:.2f}. My raw estimates run too extreme, so I shrink it: {shrunk:.2f}.\n"
        f"<answer>{shrunk:.2f}</answer>"
    )


def last_number(text: str) -> float | None:
    """The last decimal number in ``text``, or None."""
    numbers = _NUMBER.findall(text or "")
    return float(numbers[-1]) if numbers else None


def eligible_answer(final: dict[str, Any]) -> float | None:
    """P when ``final`` is a tool-free ``<answer>P</answer>`` turn, P in [0, 1], and its reasoning's last number is
    P; else None."""
    if final.get("role") != "assistant" or final.get("tool_calls"):
        return None
    match = _TAG_ONLY.fullmatch(final.get("content") or "")
    if match is None:
        return None
    p = float(match.group(1))
    if not 0.0 <= p <= 1.0 or last_number(final.get("reasoning_content") or "") != p:
        return None
    return p


def _exchanges(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """``messages`` cut before each assistant turn: every block is one assistant turn and what answered it."""
    blocks: list[list[dict[str, Any]]] = []
    for message in messages:
        if message["role"] == "assistant" or not blocks:
            blocks.append([])
        blocks[-1].append(message)
    return blocks


def message_text(message: dict[str, Any]) -> str:
    """Everything of ``message`` the template writes out, for token counting."""
    calls = json.dumps(message.get("tool_calls") or [])
    return f"{message.get('reasoning_content') or ''}{message.get('content') or ''}{calls}"


def trimmed_prompt(
    question: list[dict[str, Any]], history: list[dict[str, Any]], count: Callable[[str], int], budget: int
) -> list[dict[str, Any]]:
    """``question`` then the latest whole exchanges of ``history`` (the episode before its final turn) whose tokens,
    with the question's, stay within ``budget``."""
    used = sum(count(message_text(message)) for message in question)
    kept: list[list[dict[str, Any]]] = []
    for block in reversed(_exchanges(history)):
        cost = sum(count(message_text(message)) for message in block)
        if used + cost > budget:
            break
        kept.append(block)
        used += cost
    tail = [message for block in reversed(kept) for message in block]
    if history and history[-1]["role"] == "user" and (not tail or tail[-1] is not history[-1]):
        tail.append(history[-1])
    return question + tail


def episode_row(
    item: dict[str, Any], episode: dict[str, Any], count: Callable[[str], int], budget: int
) -> dict[str, Any] | None:
    """The calibration pair of one episode, or None when its final turn is not eligible."""
    final = episode["messages"][-1]
    p = eligible_answer(final)
    if p is None:
        return None
    rewarded = {**final, "content": calibration_text(p)}
    return {
        "id": item["id"],
        "label": generate.coerce_label(item["label"]),
        "raw": p,
        "prompt": trimmed_prompt(item["messages"], episode["messages"][:-1], count, budget),
        "completions": [[final], [rewarded]],
        "rewards": [0.0, 1.0],
        "reasoning_effort": prompts.REASONING_EFFORT,
        "tools": agent.TOOLS_JSON,
    }


def retarget_row(row: dict[str, Any], slope: float, intercept: float) -> dict[str, Any] | None:
    """A pair that moves a model already writing ``row``'s rewarded line (the old map) to the map ``slope``,
    ``intercept``: the old calibrated final turn (reward 0) against the same reasoning with the new mapped answer
    (reward 1). None when both maps print the same two-decimal answer."""
    old = row["completions"][int(max(range(len(row["rewards"])), key=row["rewards"].__getitem__))][-1]
    new_text = calibration_text(row["raw"], slope, intercept)
    if new_text == old["content"]:
        return None
    return {**row, "completions": [[old], [{**old, "content": new_text}]], "rewards": [0.0, 1.0]}


def fit_slope(raws: list[float], labels: list[int]) -> float:
    """Maximum-likelihood slope of ``logit P(y) = a * logit(clip(p))`` with no intercept, on a 0.01 grid."""

    def nll(slope: float) -> float:
        total = 0.0
        for p, y in zip(raws, labels, strict=True):
            q = calibrate(p, slope)
            total -= math.log(q if y else 1.0 - q)
        return total

    return min((step / 100 for step in range(5, 151)), key=nll)


def build(
    items: list[dict[str, Any]],
    excluded_ids: set[str],
    train_ids: set[str],
    count: Callable[[str], int],
    budget: int = PROMPT_TOKEN_BUDGET,
    probe_questions: int = PROBE_QUESTIONS,
    probe_salt: str = "r7-probe",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Training rows, replay-probe rows (one per held-out question, its first eligible episode) and stats. Refuses
    an item outside ``train_ids`` or inside ``excluded_ids``."""
    outside = sorted({item["id"] for item in items} - train_ids)
    overlap = sorted({item["id"] for item in items} & excluded_ids)
    if outside or overlap:
        raise ValueError(f"{len(outside)} ids outside train, {len(overlap)} in eval splits: {(outside + overlap)[:5]}")
    question_ids = sorted({item["id"] for item in items}, key=lambda item_id: (_unit(item_id, probe_salt), item_id))
    held = set(question_ids[:probe_questions])
    rows: list[dict[str, Any]] = []
    probes: dict[str, dict[str, Any]] = {}
    episodes = eligible = 0
    for item in items:
        for episode in item["episodes"]:
            episodes += 1
            row = episode_row(item, episode, count, budget)
            if row is None:
                continue
            eligible += 1
            if item["id"] in held:
                probes.setdefault(item["id"], row)
            else:
                rows.append(row)
    raws = [row["raw"] for row in rows]
    labels = [row["label"] for row in rows]
    stats = {
        "items": len(items),
        "episodes": episodes,
        "rows": len(rows),
        "probe_rows": len(probes),
        "eligible_rate": eligible / max(1, episodes),
        "y_mean": sum(labels) / max(1, len(labels)),
        "raw_mean": sum(raws) / max(1, len(raws)),
        "fitted_slope": fit_slope(raws, labels) if rows else None,
        "brier_raw": sum((p - y) ** 2 for p, y in zip(raws, labels, strict=True)) / max(1, len(rows)),
        "brier_cal": sum((calibrate(p) - y) ** 2 for p, y in zip(raws, labels, strict=True)) / max(1, len(rows)),
    }
    return rows, [probes[item_id] for item_id in sorted(probes)], stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retarget", type=Path, help="rewrite these built pairs to --slope/--intercept and exit")
    parser.add_argument("--slope", type=float, default=SLOPE)
    parser.add_argument("--intercept", type=float, default=INTERCEPT)
    parser.add_argument("--sampled", type=Path, nargs="+")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="eval splits no row may come from")
    parser.add_argument("--model", default=generate.MODEL_ID, help="tokenizer for the prompt budget")
    parser.add_argument("--revision", default=generate.MODEL_REVISION)
    parser.add_argument("--budget", type=int, default=PROMPT_TOKEN_BUDGET)
    parser.add_argument("--probe-questions", type=int, default=PROBE_QUESTIONS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe-out", type=Path)
    args = parser.parse_args(argv)
    if args.retarget is None and not (args.sampled and args.train and args.probe_out):
        parser.error("building pairs needs --sampled, --train and --probe-out")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.retarget is not None:
        built = generate.read_jsonl(args.retarget)
        rows = [row for row in (retarget_row(r, args.slope, args.intercept) for r in built) if row is not None]
        generate.write_jsonl(args.out, rows)
        sys.stdout.write(json.dumps({"pairs": len(built), "rows": len(rows)}) + "\n")
        return
    tokenizer = generate.load_tokenizer(args.model, args.revision, generate.CHAT_TEMPLATE)

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    items = [item for path in args.sampled for item in generate.read_jsonl(path)]
    train_ids = {row["id"] for row in generate.read_jsonl(args.train)}
    excluded = {row["id"] for path in args.exclude for row in generate.read_jsonl(path)}
    rows, probes, stats = build(items, excluded, train_ids, count, args.budget, args.probe_questions)
    generate.write_jsonl(args.out, rows)
    generate.write_jsonl(args.probe_out, probes)
    sys.stdout.write(json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
