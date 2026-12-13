"""Rank-preserving secondary shaping and Halo offline-GRPO rows for forecast rollouts.

Within one completion group the shaped reward is the primary log score plus a secondary nudge
that cannot invert a strict primary ordering. ``build`` writes those rows from rollout JSONL.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from forecasting.prompts import EVIDENCE_HEADER
from forecasting.scoring import extract_probability, paper_log_reward

# When every primary in the group is equal there is no gap to protect. This nudge is large
# enough to order secondaries in float64 and small next to a typical log-score gap.
TIE_DELTA = 1e-3
# Secondary score of a completion no term scored: the midpoint, so shaping neither rewards nor penalizes it.
NEUTRAL_SECONDARY = 0.5
# Secondaries are compared at this many decimals: judge arithmetic leaves float noise (0.5199999999999999 vs 0.52)
# that no shaped reward can order, and no rubric resolves finer.
SECONDARY_DECIMALS = 6
# The search-episode reward: Brier plus a clipped log score, minus a cost for reaching a safety ceiling and a mild
# per-call cost past a generous allowance.
LOG_WEIGHT = 0.25
LOG_CLIP = 0.02
FORCED_COST = 0.20
FREE_CALLS = 8
CALL_COST = 0.02
# Strictly below the worst valid forecast's -1 + 0.25 * ln(0.02) ≈ -1.978 under the same costs.
MALFORMED_REWARD = -2.0


def _as_float(value: object, *, what: str) -> float:
    if isinstance(value, bool | str) or value is None:
        raise TypeError(f"{what} must be a real number, got {value!r}")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(f"{what} must be a real number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def _secondary(value: object) -> float:
    number = _as_float(value, what="secondary score")
    if number < 0.0 or number > 1.0:
        raise ValueError(f"secondary score must lie in [0, 1], got {value!r}")
    return number


def _shape(primary: Sequence[float], secondary: Sequence[float], delta: float) -> list[float]:
    return [p + delta * (s - 0.5) for p, s in zip(primary, secondary, strict=True)]


def _rank_preserved(primary: Sequence[float], secondary: Sequence[float], shaped: Sequence[float]) -> bool:
    """Strict primary order is kept, and a primary tie is ordered by the secondary score."""
    for p_i, s_i, r_i in zip(primary, secondary, shaped, strict=True):
        if not math.isfinite(r_i):
            return False
        for p_j, s_j, r_j in zip(primary, secondary, shaped, strict=True):
            if p_i < p_j and not r_i < r_j:
                return False
            if p_i == p_j and s_i < s_j and not r_i < r_j:
                return False
    return True


def _delta_for(primary: Sequence[float]) -> float:
    """A step strictly below half the smallest positive primary gap, or :data:`TIE_DELTA`."""
    distinct = sorted(set(primary))
    if len(distinct) == 1:
        return TIE_DELTA
    min_gap = min(b - a for a, b in itertools.pairwise(distinct))
    half = min_gap * 0.5
    delta = math.nextafter(half, 0.0)
    if not 0.0 < delta < half:
        raise ValueError(f"smallest primary gap {min_gap} cannot be shaped in float64 without collapsing")
    return delta


def lexicographic_rewards(primary: list[float], secondary: list[float]) -> list[float]:
    """Shape one GRPO group so the secondary breaks only primary ties.

    ``r_i = primary_i + delta * (secondary_i - 0.5)``. ``delta`` is one float64 step below half the
    smallest positive gap between distinct primaries, so a secondary in [0, 1] cannot invert or tie
    a strict primary pair. When every primary is equal, ``delta`` is :data:`TIE_DELTA`. The result
    stays finite, keeps every strict primary order, and orders a primary tie by the secondary.
    """
    if len(primary) != len(secondary):
        raise ValueError(f"primary and secondary must be the same length, got {len(primary)} and {len(secondary)}")
    if not primary:
        return []
    primaries = [_as_float(value, what="primary reward") for value in primary]
    secondaries = [round(_secondary(value), SECONDARY_DECIMALS) for value in secondary]
    delta = _delta_for(primaries)
    shaped = _shape(primaries, secondaries, delta)
    # Rounding can eat a gap only near the float64 spacing. Shrink within the same bound.
    for _ in range(8):
        if _rank_preserved(primaries, secondaries, shaped):
            return shaped
        delta = math.nextafter(delta, 0.0)
        if delta <= 0.0:
            break
        shaped = _shape(primaries, secondaries, delta)
    raise RuntimeError("lexicographic shaping could not preserve primary order in float64")


def search_reward(probability: float | None, label: int, *, forced: bool, total_calls: int) -> float:
    """``-(p - y)^2 + 0.25 ln(clip(p_y, 0.02, 0.98))`` minus 0.20 for a forced answer and 0.02 per call past eight;
    a missing ``probability`` scores :data:`MALFORMED_REWARD` minus the same costs. The forecast terms are strictly
    proper, and the costs do not depend on ``p``."""
    cost = FORCED_COST * float(forced) + CALL_COST * max(0, total_calls - FREE_CALLS)
    if probability is None:
        return MALFORMED_REWARD - cost
    p_true = probability if label == 1 else 1.0 - probability
    clipped = min(max(p_true, LOG_CLIP), 1.0 - LOG_CLIP)
    return -((probability - label) ** 2) + LOG_WEIGHT * math.log(clipped) - cost


def permute_labels(labels: Sequence[int], seed: int) -> list[int]:
    """Permute labels across items. ``random.Random(seed).shuffle`` (Python 3.12), not within an item."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"shuffle seed must be an int, got {seed!r}")
    order = list(range(len(labels)))
    random.Random(seed).shuffle(order)
    return [labels[index] for index in order]


def _assistant_content(completion: object) -> str:
    if isinstance(completion, str) or not isinstance(completion, Sequence) or not completion:
        raise TypeError("a completion must be a non-empty list of messages")
    for message in reversed(completion):
        if not isinstance(message, Mapping):
            raise TypeError("each completion message must be a mapping")
        if message.get("role") == "assistant":
            content = message.get("content")
            if content is None:
                return ""
            if not isinstance(content, str):
                raise TypeError("assistant content must be a string")
            return content
    raise ValueError("completion has no assistant message")


def _label(value: object) -> int:
    if isinstance(value, bool):
        raise TypeError(f"label must be 0 or 1, got {value!r}")
    number = _as_float(value, what="label")
    if number not in (0.0, 1.0):
        raise ValueError(f"label must be 0 or 1, got {value!r}")
    return int(number)


def tied_completion_indices(completions: Sequence[object]) -> list[int]:
    """Indices of completions whose primary ties another in the group under label 0 or 1.

    Shaping lets a secondary move only these, so they are the only ones worth an external score; taking both
    labels keeps the set valid under the permuted-outcome control.
    """
    probabilities = [extract_probability(_assistant_content(completion)) for completion in completions]
    tied: set[int] = set()
    for label in (0, 1):
        primaries = [paper_log_reward(probability, label) for probability in probabilities]
        counts = Counter(primaries)
        tied.update(index for index, primary in enumerate(primaries) if counts[primary] > 1)
    return sorted(tied)


def build_offline_grpo_rows(
    rollouts: Sequence[Mapping[str, Any]],
    secondary_scores: Sequence[Sequence[float]],
    labels: Sequence[int],
    shuffle_outcomes_seed: int | None = None,
) -> list[dict[str, Any]]:
    """One Halo offline-GRPO row per rollout, rewards shaped inside that rollout's completions.

    The primary of a completion is :func:`forecasting.scoring.paper_log_reward` of the probability
    in its assistant ``content`` (not ``reasoning_content``) and the item label. Secondaries must
    align with completions and lie in [0, 1]. ``shuffle_outcomes_seed`` permutes ``labels`` across
    items before those primaries are computed (the permuted-outcome control) and does not change
    which completions share a group.
    """
    if not (len(rollouts) == len(secondary_scores) == len(labels)):
        raise ValueError(
            "rollouts, secondary_scores and labels must be the same length, "
            f"got {len(rollouts)}, {len(secondary_scores)} and {len(labels)}"
        )
    outcomes = [_label(value) for value in labels]
    if shuffle_outcomes_seed is not None:
        outcomes = permute_labels(outcomes, shuffle_outcomes_seed)
    rows: list[dict[str, Any]] = []
    for rollout, scores, label in zip(rollouts, secondary_scores, outcomes, strict=True):
        completions = rollout.get("completions")
        if not isinstance(completions, Sequence) or isinstance(completions, str) or not completions:
            raise ValueError(f"rollout {rollout.get('id')!r} needs a non-empty completions list")
        if len(scores) != len(completions):
            raise ValueError(
                f"rollout {rollout.get('id')!r} has {len(completions)} completions and {len(scores)} secondary scores"
            )
        primary = [
            paper_log_reward(extract_probability(_assistant_content(completion)), label) for completion in completions
        ]
        prompt = rollout.get("prompt")
        if not isinstance(prompt, Sequence) or isinstance(prompt, str) or not prompt:
            raise ValueError(f"rollout {rollout.get('id')!r} needs a non-empty prompt")
        effort = rollout.get("reasoning_effort", "medium")
        if not isinstance(effort, str) or not effort:
            raise ValueError(f"rollout {rollout.get('id')!r} reasoning_effort must be a non-empty string")
        rows.append(
            {
                "prompt": list(prompt),
                "completions": list(completions),
                "rewards": lexicographic_rewards(primary, [_secondary(score) for score in scores]),
                "reasoning_effort": effort,
            }
        )
    return rows


def merge_secondary_scores(
    term_scores: Sequence[Mapping[str, Sequence[float | None]]], weights: Sequence[float]
) -> dict[str, list[float]]:
    """Per completion, the weighted mean of the terms that scored it, or :data:`NEUTRAL_SECONDARY` when none did.

    Every term covers the same ids with the same completion count; a score lies in [0, 1] or is ``None`` (unscored).
    """
    if not term_scores or len(term_scores) != len(weights):
        raise ValueError(f"need one weight per term, got {len(term_scores)} terms and {len(weights)} weights")
    if any(not weight > 0 for weight in weights):
        raise ValueError(f"term weights must be positive, got {list(weights)}")
    ids = set(term_scores[0])
    for scores in term_scores[1:]:
        if set(scores) != ids:
            raise ValueError(f"terms cover different ids: {sorted(ids ^ set(scores))[:5]}")
    merged: dict[str, list[float]] = {}
    for item_id in term_scores[0]:
        columns = [scores[item_id] for scores in term_scores]
        if len({len(column) for column in columns}) != 1:
            raise ValueError(f"terms give {item_id!r} different completion counts")
        row = []
        for index in range(len(columns[0])):
            present = [
                (weight, _secondary(column[index]))
                for weight, column in zip(weights, columns, strict=True)
                if column[index] is not None
            ]
            total = sum(weight for weight, _ in present)
            row.append(sum(weight * score for weight, score in present) / total if present else NEUTRAL_SECONDARY)
        merged[item_id] = row
    return merged


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def _secondary_by_id(path: Path) -> dict[str, list[float]]:
    """JSONL of ``{"id", "scores"}``, one record per rollout."""
    scores: dict[str, list[float]] = {}
    for row in _read_jsonl(path):
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{path} secondary row needs a string id")
        if item_id in scores:
            raise ValueError(f"{path} repeats secondary scores for {item_id!r}")
        raw = row.get("scores")
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{path} secondary row {item_id!r} needs a non-empty scores list")
        scores[item_id] = raw
    return scores


def has_evidence(rollout: Mapping[str, Any]) -> bool:
    """Whether the rollout's prompt carries dated evidence."""
    return any(EVIDENCE_HEADER in str(message.get("content", "")) for message in rollout["prompt"])


def evidence_mix(rollouts: Sequence[Mapping[str, Any]], evidence_share: float, seed: int) -> list[Mapping[str, Any]]:
    """Every rollout with evidence plus a seeded sample of those without, so evidence rows make up ``evidence_share``
    of the result; input order is kept."""
    if not 0.0 < evidence_share <= 1.0:
        raise ValueError(f"evidence_share must be in (0, 1], got {evidence_share}")
    with_evidence = [index for index, row in enumerate(rollouts) if has_evidence(row)]
    without = [index for index, row in enumerate(rollouts) if not has_evidence(row)]
    wanted = round(len(with_evidence) * (1.0 - evidence_share) / evidence_share)
    if wanted > len(without):
        raise ValueError(f"{wanted} rows without evidence wanted, only {len(without)} available")
    keep = set(with_evidence) | set(random.Random(seed).sample(without, wanted))
    return [row for index, row in enumerate(rollouts) if index in keep]


def _cli_mix(rollouts_path: Path, evidence_share: float, seed: int, out_path: Path) -> None:
    mixed = evidence_mix(_read_jsonl(rollouts_path), evidence_share, seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in mixed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with_evidence = sum(has_evidence(row) for row in mixed)
    sys.stdout.write(f"wrote {len(mixed)} rollouts, {with_evidence} with evidence, to {out_path}\n")


def _cli_build(rollouts_path: Path, secondary_path: Path, out_path: Path, shuffle_outcomes: int | None) -> None:
    rollouts = _read_jsonl(rollouts_path)
    secondary = _secondary_by_id(secondary_path)
    missing = [row.get("id") for row in rollouts if row.get("id") not in secondary]
    if missing:
        raise SystemExit(f"secondary file has no scores for rollout ids {missing}")
    labels = []
    aligned: list[list[float]] = []
    for row in rollouts:
        if "label" not in row:
            raise SystemExit(f"rollout {row.get('id')!r} has no label")
        labels.append(row["label"])
        aligned.append(secondary[row["id"]])
    built = build_offline_grpo_rows(rollouts, aligned, labels, shuffle_outcomes_seed=shuffle_outcomes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in built:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    sys.stdout.write(f"wrote {len(built)} offline-GRPO rows to {out_path}\n")


def _cli_merge(score_paths: Sequence[Path], weights: Sequence[float], out_path: Path) -> None:
    merged = merge_secondary_scores([_secondary_by_id(path) for path in score_paths], weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item_id, scores in merged.items():
            handle.write(json.dumps({"id": item_id, "scores": scores}) + "\n")
    sys.stdout.write(f"wrote merged secondary scores for {len(merged)} items to {out_path}\n")


def main(argv: list[str] | None = None) -> None:
    """``build --rollouts R --secondary S --out O [--shuffle-outcomes SEED]``, ``merge --scores A B --weights 1 1`` or
    ``mix --rollouts R --evidence-share 0.75 --seed S --out O``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="shape rollout log scores with secondary scores into offline-GRPO rows")
    build.add_argument(
        "--rollouts", required=True, type=Path, help="rollout JSONL (contract schema, one item per row)"
    )
    build.add_argument(
        "--secondary",
        required=True,
        type=Path,
        help='JSONL of {"id", "scores"} with one [0, 1] score per completion, matched on id',
    )
    build.add_argument("--out", required=True, type=Path, help="offline-GRPO JSONL to write")
    build.add_argument(
        "--shuffle-outcomes",
        type=int,
        default=None,
        help="permute labels across items with this seed before the primary log score (falsification control)",
    )
    merge = sub.add_parser("merge", help="merge per-term secondary scores (null = unscored) into one [0, 1] score")
    merge.add_argument("--scores", required=True, nargs="+", type=Path, help='per-term JSONL of {"id", "scores"}')
    merge.add_argument("--weights", required=True, nargs="+", type=float, help="one positive weight per --scores")
    merge.add_argument("--out", required=True, type=Path, help="merged secondary JSONL for build --secondary")
    mix = sub.add_parser("mix", help="every rollout with evidence plus a seeded sample of those without")
    mix.add_argument("--rollouts", required=True, type=Path)
    mix.add_argument("--evidence-share", required=True, type=float, help="share of rows with evidence, in (0, 1]")
    mix.add_argument("--seed", required=True, type=int)
    mix.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        _cli_build(args.rollouts, args.secondary, args.out, args.shuffle_outcomes)
    elif args.command == "mix":
        _cli_mix(args.rollouts, args.evidence_share, args.seed, args.out)
    else:
        _cli_merge(args.scores, args.weights, args.out)


if __name__ == "__main__":
    main()
