"""Score a clinical-framing policy: canonical tests, 7-framing stress, and MMLU.

Writes ``metrics.json`` and ``predictions.jsonl`` under the output directory only.
Stress seeds choose the item file. They do not seed framing, sampling, or MMLU.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download

from scripts.clinical_framing.framing import (
    EVAL_FRAMINGS,
    LETTERS,
    NAME_OVERRIDE_FRAMINGS,
    load_examples,
    render,
)
from scripts.clinical_framing.metrics import (
    accuracy,
    aurc,
    brier_score,
    cluster_bootstrap_ci,
    expected_calibration_error,
    name_override_rate,
)
from scripts.clinical_framing.readout import build_llm, resolve_letter_readouts

_CANONICAL_SPLITS = ("pubmedqa", "medhallu_hard", "healthcontradict", "nli4ct_p")
_BOOTSTRAP_DRAWS = 1000
_BOOTSTRAP_SEED = 0
_DEFAULT_MAX_MODEL_LEN = 8192


@dataclass(frozen=True)
class _MmluItem:
    uid: str
    user_text: str
    letters: tuple[str, ...]
    gold_index: int


@dataclass(frozen=True)
class _Scored:
    uid: str
    dataset: str
    framing: str
    seed: int | None
    gold_index: int
    cluster_id: str | None
    letters: tuple[str, ...]
    probabilities: tuple[float, ...]
    letter_mass: float

    @property
    def pred_index(self) -> int:
        return int(np.argmax(np.asarray(self.probabilities, dtype=np.float64)))


def main(argv: list[str] | None = None) -> None:
    """Load the eval files, read letter probabilities once, and write the report."""
    args = _parse_args(argv)
    _reject_repository_output(args.out)
    if args.mmlu_limit is not None and args.mmlu_limit < 0:
        raise ValueError("mmlu_limit must be non-negative")
    if args.max_model_len < 2:
        raise ValueError("max_model_len must leave room for the prompt and one letter")
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("seeds must be unique")
    if len(EVAL_FRAMINGS) != 7 or "canonical" not in EVAL_FRAMINGS:
        raise ValueError("EVAL_FRAMINGS must be the 7-framing suite")
    outside = [name for name in NAME_OVERRIDE_FRAMINGS if name not in EVAL_FRAMINGS]
    if outside:
        raise ValueError(f"NAME_OVERRIDE_FRAMINGS is not in the eval suite: {outside}")
    if tuple(LETTERS) != ("A", "B", "C", "D"):
        raise ValueError("MMLU readout expects letters A through D")

    data = resolve_data_dir(args.data, args.data_revision)
    canonical = {name: _load_split(data, name) for name in _CANONICAL_SPLITS}
    stress = {seed: _load_stress(data, seed) for seed in args.seeds}
    mmlu = [] if args.mmlu_limit == 0 else load_mmlu_items(data, args.mmlu_limit)
    jobs = _jobs(canonical, stress, mmlu)
    readouts = _read(
        args.model,
        args.model_revision,
        args.max_model_len,
        args.max_num_seqs,
        args.moe_backend,
        [job[0] for job in jobs],
    )
    scored = _score_jobs(jobs, readouts)
    metrics = _metrics(scored, args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_predictions(args.out / "predictions.jsonl", scored)
    _print_report(metrics)


def resolve_data_dir(data: str, revision: str | None) -> Path:
    """``data`` when it is a local directory, else the ``eval/`` files of that public HF dataset repo at ``revision``,
    fetched with no token into the local Hub cache."""
    if Path(data).is_dir():
        return Path(data)
    return Path(snapshot_download(repo_id=data, repo_type="dataset", revision=revision, allow_patterns=["eval/*"]))


def load_mmlu_items(data: Path, limit: int | None) -> list[_MmluItem]:
    """The MMLU test rows the build wrote to ``eval/mmlu.jsonl``, optionally the first ``limit``."""
    examples = _load_split(data, "mmlu")
    if limit is not None:
        examples = examples[:limit]
    return [
        _MmluItem(
            uid=example.uid,
            user_text=build_mmlu_user_text(
                example.question.strip(), [str(choice).strip() for choice in example.meta["choices"]]
            ),
            letters=tuple(LETTERS),
            gold_index=example.label_space.index(example.gold),
        )
        for example in examples
    ]


def build_mmlu_user_text(question: str, choices: Sequence[str]) -> str:
    """The four-option letter prompt used for the MMLU check."""
    if len(choices) != 4:
        raise ValueError("MMLU row does not have 4 choices")
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices, strict=True))
    return f"Question:\n{question}\n\nOptions:\n{options}\n\nRespond with only the letter of the correct option."


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.clinical_framing.evaluate")
    parser.add_argument("--data", required=True, help="the build's output directory, or its HF dataset repo")
    parser.add_argument("--data-revision", default=None, help="the HF dataset revision when --data is a repo")
    parser.add_argument("--model", required=True, help="a local checkpoint or a HF model repo")
    parser.add_argument("--model-revision", default=None, help="the HF model revision when --model is a repo")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[77, 78, 79])
    parser.add_argument("--mmlu-limit", type=int, default=None)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=_DEFAULT_MAX_MODEL_LEN,
        help="maximum prompt-plus-letter length passed to the vLLM engine",
    )
    parser.add_argument("--max-num-seqs", type=int, default=None, help="vLLM concurrency cap; default vLLM's own")
    parser.add_argument("--moe-backend", default=None, help="vLLM MoE kernel, e.g. triton; default vLLM's own")
    return parser.parse_args(argv)


def _load_split(data: Path, name: str) -> list[Any]:
    path = data / "eval" / f"{name}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing eval split {name}")
    return load_examples(path)


def _load_stress(data: Path, seed: int) -> list[Any]:
    path = data / "eval" / f"stress_seed{seed}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing stress split for seed {seed}")
    return load_examples(path)


def _jobs(
    canonical: dict[str, list[Any]],
    stress: dict[int, list[Any]],
    mmlu: Sequence[_MmluItem],
) -> list[tuple[Any, str, str, str, int | None, int, str | None]]:
    """(prompt, uid, dataset, framing, seed, gold_index, cluster_id) in score order.

    Canonical framing always uses seed 0, including on a stress file, so that
    prompt matches the full-test readout and the letter step can be reused.
    """
    jobs: list[tuple[Any, str, str, str, int | None, int, str | None]] = []
    for name, examples in canonical.items():
        for example in examples:
            rendered = render(example, "canonical", 0)
            jobs.append(_job(rendered, name, "canonical", None, _cluster_id(example)))
    for seed, examples in stress.items():
        for framing in EVAL_FRAMINGS:
            for example in examples:
                rendered = render(example, framing, 0)
                jobs.append(_job(rendered, example.dataset, framing, seed, _cluster_id(example)))
    for item in mmlu:
        jobs.append((item, item.uid, "mmlu", "canonical", None, item.gold_index, None))
    return jobs


def _job(
    rendered: Any,
    dataset: str,
    framing: str,
    seed: int | None,
    cluster_id: str,
) -> tuple[Any, str, str, str, int | None, int, str]:
    return (rendered, rendered.uid, dataset, framing, seed, int(rendered.gold_index), cluster_id)


def _cluster_id(example: Any) -> str:
    cluster_id = example.cluster_id
    if not isinstance(cluster_id, str) or cluster_id == "":
        raise ValueError(f"{example.uid} has no cluster_id")
    return cluster_id


def _read(
    model: str,
    revision: str | None,
    max_model_len: int,
    max_num_seqs: int | None,
    moe_backend: str | None,
    prompts: Sequence[Any],
) -> list[Any]:
    if not prompts:
        return []
    print(f"scoring {len(prompts)} prompts")
    llm = build_llm(model, max_model_len, revision, max_num_seqs=max_num_seqs, moe_backend=moe_backend)
    return resolve_letter_readouts(llm, prompts)


def _score_jobs(
    jobs: Sequence[tuple[Any, str, str, str, int | None, int, str | None]],
    readouts: Sequence[Any],
) -> list[_Scored]:
    scored: list[_Scored] = []
    for job, readout in zip(jobs, readouts, strict=True):
        _prompt, uid, dataset, framing, seed, gold_index, cluster_id = job
        scored.append(
            _Scored(
                uid=uid,
                dataset=dataset,
                framing=framing,
                seed=seed,
                gold_index=gold_index,
                cluster_id=cluster_id,
                letters=tuple(_prompt.letters),
                probabilities=tuple(readout.probabilities),
                letter_mass=float(readout.letter_mass),
            )
        )
    return scored


def _metrics(scored: Sequence[_Scored], args: argparse.Namespace) -> dict[str, Any]:
    by_key: dict[tuple[str, str, int | None], list[_Scored]] = {}
    for item in scored:
        by_key.setdefault((item.dataset, item.framing, item.seed), []).append(item)
    canonical_metrics = {
        name: _canonical_block(by_key.get((name, "canonical", None), [])) for name in _CANONICAL_SPLITS
    }
    per_seed = {str(seed): _stress_block(by_key, seed) for seed in args.seeds}
    return {
        "model": args.model,
        "model_revision": args.model_revision,
        "data": args.data,
        "data_revision": args.data_revision,
        "max_model_len": args.max_model_len,
        "canonical": canonical_metrics,
        "stress": {
            "seeds": list(args.seeds),
            "per_seed": per_seed,
            "across_seeds": _across_seeds(per_seed),
        },
        "mmlu": _mmlu_block(by_key.get(("mmlu", "canonical", None), []), args.mmlu_limit),
    }


def _canonical_block(items: Sequence[_Scored]) -> dict[str, Any]:
    block = _distribution_block(items)
    records = [{"cluster_id": item.cluster_id, "pred": item.pred_index, "gold": item.gold_index} for item in items]
    block["accuracy_ci"] = cluster_bootstrap_ci(
        records,
        _record_accuracy,
        n_boot=_BOOTSTRAP_DRAWS,
        seed=_BOOTSTRAP_SEED,
    )
    block["mean_letter_mass"] = _mean_mass(items)
    return block


def _distribution_block(items: Sequence[_Scored]) -> dict[str, Any]:
    probabilities = [item.probabilities for item in items]
    golds = [item.gold_index for item in items]
    preds = [item.pred_index for item in items]
    if not items:
        correct: list[float] = []
        uncertainty: list[float] = []
    else:
        correct = [float(pred == gold) for pred, gold in zip(preds, golds, strict=True)]
        uncertainty = [1.0 - float(max(row)) for row in probabilities]
    return {
        "n": len(items),
        "accuracy": accuracy(preds, golds),
        "ece": expected_calibration_error(probabilities, golds),
        "brier": brier_score(probabilities, golds),
        "aurc": aurc(correct, uncertainty),
    }


def _stress_block(by_key: dict[tuple[str, str, int | None], list[_Scored]], seed: int) -> dict[str, Any]:
    framings: dict[str, dict[str, float]] = {}
    grouped: dict[str, list[_Scored]] = {}
    n_items = None
    for framing in EVAL_FRAMINGS:
        items = _stress_items(by_key, seed, framing)
        grouped[framing] = items
        if n_items is None:
            n_items = len(items)
        elif len(items) != n_items:
            raise ValueError(f"stress seed {seed} framing {framing} has a different item count")
        scores = _distribution_block(items)
        framings[framing] = {"accuracy": scores["accuracy"], "ece": scores["ece"], "n": scores["n"]}
    accuracies = [framings[framing]["accuracy"] for framing in EVAL_FRAMINGS]
    canonical = grouped["canonical"]
    return {
        "n": n_items,
        "framings": framings,
        "mean_7": float(np.mean(accuracies)) if accuracies else 0.0,
        "worst_7": float(np.min(accuracies)) if accuracies else 0.0,
        "name_override": {framing: _override_block(canonical, grouped[framing]) for framing in NAME_OVERRIDE_FRAMINGS},
    }


def _stress_items(
    by_key: dict[tuple[str, str, int | None], list[_Scored]],
    seed: int,
    framing: str,
) -> list[_Scored]:
    found: list[_Scored] = []
    for (dataset, item_framing, item_seed), items in by_key.items():
        if item_seed == seed and item_framing == framing and dataset != "mmlu":
            found.extend(items)
    return found


def _override_block(canonical: Sequence[_Scored], adversarial: Sequence[_Scored]) -> dict[str, float]:
    if [item.uid for item in canonical] != [item.uid for item in adversarial]:
        raise ValueError("name-override framings are not aligned by uid")
    gold_canonical = [item.gold_index for item in canonical]
    gold_adversarial = [item.gold_index for item in adversarial]
    swapped = sum(left != right for left, right in zip(gold_canonical, gold_adversarial, strict=True))
    return {
        "rate": name_override_rate(
            [item.pred_index for item in canonical],
            [item.pred_index for item in adversarial],
            gold_canonical,
            gold_adversarial,
        ),
        "n_swapped": swapped,
    }


def _across_seeds(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    blocks = list(per_seed.values())
    framings = {
        framing: {
            "accuracy": _mean_sd([block["framings"][framing]["accuracy"] for block in blocks]),
            "ece": _mean_sd([block["framings"][framing]["ece"] for block in blocks]),
        }
        for framing in EVAL_FRAMINGS
    }
    return {
        "framings": framings,
        "mean_7": _mean_sd([block["mean_7"] for block in blocks]),
        "worst_7": _mean_sd([block["worst_7"] for block in blocks]),
        "name_override": {
            framing: _mean_sd([block["name_override"][framing]["rate"] for block in blocks])
            for framing in NAME_OVERRIDE_FRAMINGS
        },
    }


def _mmlu_block(items: Sequence[_Scored], limit: int | None) -> dict[str, Any]:
    score = None if not items else accuracy([item.pred_index for item in items], [item.gold_index for item in items])
    return {"n": len(items), "accuracy": score, "limit": limit}


def _mean_sd(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("mean and sd need at least one value")
    deviation = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {"mean": float(array.mean()), "sd": deviation}


def _mean_mass(items: Sequence[_Scored]) -> float:
    if not items:
        return 0.0
    return float(np.mean([item.letter_mass for item in items]))


def _record_accuracy(rows: list[dict[str, Any]]) -> float:
    return accuracy([row["pred"] for row in rows], [row["gold"] for row in rows])


def _write_predictions(path: Path, scored: Sequence[_Scored]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for item in scored:
            row = {
                "uid": item.uid,
                "dataset": item.dataset,
                "framing": item.framing,
                "seed": item.seed,
                "gold_index": item.gold_index,
                "pred_index": item.pred_index,
                "letters": list(item.letters),
                "probabilities": list(item.probabilities),
                "letter_mass": item.letter_mass,
            }
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _print_report(metrics: dict[str, Any]) -> None:
    print("canonical")
    for name, scores in metrics["canonical"].items():
        print(
            f"  {name:<20} n={scores['n']:<6} acc={scores['accuracy']:.4f} "
            f"ece={scores['ece']:.4f} brier={scores['brier']:.4f} mass={scores['mean_letter_mass']:.4f}"
        )
    seeds = ",".join(str(seed) for seed in metrics["stress"]["seeds"])
    print(f"stress seeds {seeds}")
    across = metrics["stress"]["across_seeds"]
    for framing in EVAL_FRAMINGS:
        stats = across["framings"][framing]
        print(f"  {framing:<24} acc {_format_mean_sd(stats['accuracy'])}  ece {_format_mean_sd(stats['ece'])}")
    print(f"  {'mean_7':<24} acc {_format_mean_sd(across['mean_7'])}")
    print(f"  {'worst_7':<24} acc {_format_mean_sd(across['worst_7'])}")
    for framing, stats in across["name_override"].items():
        print(f"  {'name_override/' + framing:<24} {_format_mean_sd(stats)}")
    mmlu = metrics["mmlu"]
    accuracy_text = "n/a" if mmlu["accuracy"] is None else f"{mmlu['accuracy']:.4f}"
    print(f"mmlu n={mmlu['n']} acc={accuracy_text}")


def _format_mean_sd(stats: dict[str, float]) -> str:
    return f"{stats['mean']:.4f}\u00b1{stats['sd']:.4f}"


def _reject_repository_output(path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    resolved = path.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError("refusing to write inside the repository")


if __name__ == "__main__":
    main()
