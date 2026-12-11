"""Offline-GRPO rows from a policy's letter probabilities on the pool.

Every group with ``p(gold)`` below the easy threshold is kept. A seeded fraction
of the rest is kept. An optional cap then subsamples, hard groups first.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.clinical_framing.readout import build_llm, resolve_letter_readouts
from scripts.clinical_framing.reward import build_group

_HISTOGRAM_BINS = 10
# Clipped clinical passages are 3072 tokens; this covers the question, options and chat template.
_DEFAULT_MAX_MODEL_LEN = 8192


def select_group_indices(
    gold_probabilities: Sequence[float],
    *,
    easy_threshold: float,
    easy_fraction: float,
    max_groups: int | None,
    seed: int,
) -> list[int]:
    """Pool indices to keep, hard groups in pool order then the seeded easy subset.

    ``p(gold) < easy_threshold`` is hard and is always kept until a cap forces a
    seeded subset of the hard groups. The easy count is the floor of
    ``easy_fraction`` times the easy pool. The cap and the easy draw both use
    ``seed`` and do not depend on each other.
    """
    if not 0.0 <= easy_threshold <= 1.0:
        raise ValueError("easy_threshold must be in [0, 1]")
    if not 0.0 <= easy_fraction <= 1.0:
        raise ValueError("easy_fraction must be in [0, 1]")
    if max_groups is not None and max_groups < 1:
        raise ValueError("max_groups must be positive")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    probabilities = [float(probability) for probability in gold_probabilities]
    for index, probability in enumerate(probabilities):
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            raise ValueError(f"gold probability at {index} is outside [0, 1]")
    hard = [index for index, probability in enumerate(probabilities) if probability < easy_threshold]
    easy = [index for index, probability in enumerate(probabilities) if probability >= easy_threshold]
    chosen_easy = _sample_sorted(easy, _easy_count(len(easy), easy_fraction), seed)
    if max_groups is not None and len(hard) + len(chosen_easy) > max_groups:
        if len(hard) >= max_groups:
            return _sample_sorted(hard, max_groups, seed)
        return hard + _sample_sorted(chosen_easy, max_groups - len(hard), seed)
    return hard + chosen_easy


def build_rollout_rows(
    pool_rows: Sequence[Mapping[str, Any]],
    letter_probabilities: Sequence[Sequence[float]],
    indices: Sequence[int],
) -> list[dict[str, Any]]:
    """Offline-GRPO rows for ``indices``, in that order."""
    if len(pool_rows) != len(letter_probabilities):
        raise ValueError("pool rows and letter probabilities differ in length")
    return [build_group(pool_rows[index], letter_probabilities[index]) for index in indices]


def summarize_rollouts(
    gold_probabilities: Sequence[float],
    letter_masses: Sequence[float],
    selected: Sequence[int],
    *,
    easy_threshold: float,
    easy_fraction: float,
    max_groups: int | None,
    seed: int,
) -> dict[str, Any]:
    """Counts, letter-mass range and a 10-bin histogram of ``p(gold)``."""
    if len(gold_probabilities) != len(letter_masses):
        raise ValueError("gold probabilities and letter masses differ in length")
    chosen_probabilities = [float(gold_probabilities[index]) for index in selected]
    chosen_masses = [float(letter_masses[index]) for index in selected]
    n_hard_selected = sum(probability < easy_threshold for probability in chosen_probabilities)
    return {
        "n_pool": len(gold_probabilities),
        "n_selected": len(selected),
        "n_hard_pool": sum(float(probability) < easy_threshold for probability in gold_probabilities),
        "n_hard_selected": n_hard_selected,
        "n_easy_selected": len(selected) - n_hard_selected,
        "easy_threshold": easy_threshold,
        "easy_fraction": easy_fraction,
        "max_groups": max_groups,
        "seed": seed,
        "letter_mass_selected": _range_stats(chosen_masses),
        "letter_mass_pool": _range_stats(letter_masses),
        "gold_probability_histogram_selected": gold_probability_histogram(chosen_probabilities),
    }


def assemble_rollouts(
    pool_rows: Sequence[Mapping[str, Any]],
    letter_probabilities: Sequence[Sequence[float]],
    letter_masses: Sequence[float],
    *,
    easy_threshold: float,
    easy_fraction: float,
    max_groups: int | None,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Selected offline-GRPO rows and the summary of that selection."""
    if len(pool_rows) != len(letter_probabilities) or len(pool_rows) != len(letter_masses):
        raise ValueError("pool rows, letter probabilities and letter masses differ in length")
    gold_probabilities = []
    for index, (row, probabilities) in enumerate(zip(pool_rows, letter_probabilities, strict=True)):
        gold_index = row["gold_index"]
        if isinstance(gold_index, bool) or not isinstance(gold_index, int):
            raise ValueError(f"pool row {index} gold_index must be an int")
        if gold_index < 0 or gold_index >= len(probabilities):
            raise ValueError(f"pool row {index} gold_index is outside letters")
        gold_probabilities.append(float(probabilities[gold_index]))
    selected = select_group_indices(
        gold_probabilities,
        easy_threshold=easy_threshold,
        easy_fraction=easy_fraction,
        max_groups=max_groups,
        seed=seed,
    )
    rows = build_rollout_rows(pool_rows, letter_probabilities, selected)
    summary = summarize_rollouts(
        gold_probabilities,
        letter_masses,
        selected,
        easy_threshold=easy_threshold,
        easy_fraction=easy_fraction,
        max_groups=max_groups,
        seed=seed,
    )
    return rows, summary


def gold_probability_histogram(probabilities: Sequence[float], n_bins: int = _HISTOGRAM_BINS) -> dict[str, list[Any]]:
    """Counts of ``p(gold)`` on ``[0, 1]``. The last bin includes 1."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    edges = [index / n_bins for index in range(n_bins + 1)]
    counts = [0] * n_bins
    if n_bins == 1:
        counts[0] = len(list(probabilities))
    elif probabilities:
        interior = np.asarray(edges[1:-1], dtype=np.float64)
        for probability in probabilities:
            counts[int(np.digitize(float(probability), interior))] += 1
    return {"edges": edges, "counts": counts}


def main(argv: list[str] | None = None) -> None:
    """Read the pool, score it with the policy, and write the kept GRPO rows."""
    args = _parse_args(argv)
    _reject_repository_output(args.out)
    pool = _load_pool(args.data / "grpo_pool.jsonl")
    if not pool:
        rows: list[dict[str, Any]] = []
        summary = summarize_rollouts(
            [],
            [],
            [],
            easy_threshold=args.easy_threshold,
            easy_fraction=args.easy_fraction,
            max_groups=args.max_groups,
            seed=args.seed,
        )
    else:
        llm = build_llm(args.model, args.max_model_len)
        readouts = resolve_letter_readouts(llm, pool)
        rows, summary = assemble_rollouts(
            pool,
            [readout.probabilities for readout in readouts],
            [readout.letter_mass for readout in readouts],
            easy_threshold=args.easy_threshold,
            easy_fraction=args.easy_fraction,
            max_groups=args.max_groups,
            seed=args.seed,
        )
    summary["model"] = args.model
    _write_jsonl(args.out, rows)
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"kept {summary['n_selected']} / {summary['n_pool']} groups "
        f"({summary['n_hard_selected']} hard, {summary['n_easy_selected']} easy) -> {args.out}"
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.clinical_framing.rollouts")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-groups", type=int, default=None)
    parser.add_argument("--easy-threshold", type=float, default=0.95)
    parser.add_argument("--easy-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=_DEFAULT_MAX_MODEL_LEN,
        help="maximum prompt-plus-letter length passed to the vLLM engine",
    )
    return parser.parse_args(argv)


def _load_pool(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError("missing grpo pool")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("uid", "messages", "letters", "gold_index"):
                if key not in row:
                    raise ValueError(f"pool row {line_number} is missing {key}")
            rows.append(row)
    return rows


def _easy_count(n_easy: int, easy_fraction: float) -> int:
    if n_easy == 0 or easy_fraction == 0.0:
        return 0
    if easy_fraction == 1.0:
        return n_easy
    return min(n_easy, math.floor(easy_fraction * n_easy + 1e-8))


def _sample_sorted(indices: Sequence[int], k: int, seed: int) -> list[int]:
    if k <= 0 or not indices:
        return []
    if k >= len(indices):
        return list(indices)
    rng = np.random.default_rng(seed)
    picked = rng.choice(np.asarray(indices, dtype=np.int64), size=k, replace=False)
    return sorted(int(index) for index in picked)


def _range_stats(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "min": float(array.min()), "max": float(array.max())}


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _reject_repository_output(path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    resolved = path.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError("refusing to write inside the repository")


if __name__ == "__main__":
    main()
