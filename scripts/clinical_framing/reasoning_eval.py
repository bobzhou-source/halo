"""Thinking-on eval for clinical framings, GSM8K, IFEval and single-prompt latency.

One greedy vLLM engine scores the requested parts. Metrics and replies are written outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import snapshot_download

from scripts.clinical_framing.framing import (
    EVAL_FRAMINGS,
    NAME_OVERRIDE_FRAMINGS,
    Example,
    RenderedPrompt,
    load_examples,
    render,
)
from scripts.clinical_framing.ifeval_checks import check_instructions
from scripts.clinical_framing.metrics import (
    accuracy,
    brier_score,
    confidence_calibration_error,
    expected_calibration_error,
    name_override_rate,
)
from scripts.clinical_framing.readout import build_llm, resolve_letter_token_ids, resolve_thinking_prompt_token_ids
from scripts.clinical_framing.reasoning import (
    END_THINK,
    NO_EVIDENCE,
    ParsedReply,
    build_reasoning_user_text,
    is_doom_loop,
    is_grounded,
    parse_reply,
    resolve_abstain_index,
    resolve_context,
)

_LOGPROBS = 20
_WARMUP_REQUESTS = 2
_STRESS_SEEDS = (77, 78, 79)
_BENCHMARKS = ("pubmedqa", "medhallu_hard", "healthcontradict", "nli4ct_p")
_PARTS = ("clinical", "general", "latency")
_GSM8K_INSTRUCTION = "Solve the problem. End your reply with a line of the form Answer: <number>."
_ANSWER_MARK = re.compile(r"Answer:", re.IGNORECASE)
_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_LETTER_ONLY = re.compile(r"^[A-D]\.?$")
_DISTRIBUTION_STATS = ("mean", "p50", "p95")


@dataclass(frozen=True)
class ScoredReply:
    """One clinical reply reduced to the fields the seed and benchmark summaries read."""

    uid: str
    seed: int | None
    dataset: str
    framing: str
    gold_index: int
    pred_index: int
    num_options: int
    confidence: float | None
    gold_abstain: bool
    abstain_index: int | None
    grounded: bool
    quote_present: bool
    fabricated: bool
    formatted: bool
    truncated: bool
    doom_loop: bool
    think_tokens: int
    output_tokens: int
    readout: tuple[float, ...]


@dataclass(frozen=True)
class _Prompt:
    uid: str
    part: str
    dataset: str
    framing: str
    seed: int | None
    user_text: str
    kind: str
    rendered: RenderedPrompt | None = None
    gold_answer: str | None = None
    instruction_ids: tuple[str, ...] = ()
    instruction_kwargs: tuple[Mapping[str, Any], ...] = ()


def select_ordered_uids(uids: Sequence[str], n: int) -> list[str]:
    """The first ``n`` distinct uids in sha256 order. A larger ``n`` keeps every uid."""
    if n < 1:
        raise ValueError("item count must be positive")
    ordered = sorted(set(uids), key=lambda uid: hashlib.sha256(uid.encode("utf-8")).hexdigest())
    if len(ordered) != len(list(uids)):
        raise ValueError("uids are not unique")
    return ordered[:n]


def select_examples(examples: Sequence[Example], n: int) -> list[Example]:
    """``examples`` ordered by sha256 of uid, truncated to ``n``."""
    by_uid = {example.uid: example for example in examples}
    if len(by_uid) != len(list(examples)):
        raise ValueError("examples repeat a uid")
    return [by_uid[uid] for uid in select_ordered_uids([example.uid for example in examples], n)]


def resolve_think_token_count(token_ids: Sequence[int], end_think_id: int) -> int:
    """Index of the first ``</think>`` token, or the whole length when it never appears."""
    for index, token_id in enumerate(token_ids):
        if token_id == end_think_id:
            return index
    return len(token_ids)


def resolve_answer_letter_index(token_ids: Sequence[int], end_think_id: int, letter_id: int) -> int | None:
    """Last index of ``letter_id`` after the first ``</think>`` token, or None when that token is absent."""
    start = None
    for index, token_id in enumerate(token_ids):
        if token_id == end_think_id:
            start = index + 1
            break
    if start is None:
        return None
    found = None
    for index in range(start, len(token_ids)):
        if token_ids[index] == letter_id:
            found = index
    return found


def resolve_option_readout(position_logprobs: Mapping[int, float], letter_ids: Sequence[int]) -> tuple[float, ...]:
    """Softmax of the option letters' logprobs. A missing letter is -inf; all missing is uniform."""
    if not letter_ids:
        raise ValueError("letter_ids is empty")
    if len(set(letter_ids)) != len(letter_ids):
        raise ValueError("letter_ids are not distinct")
    values: list[float] = []
    for token_id in letter_ids:
        if token_id not in position_logprobs:
            values.append(float("-inf"))
            continue
        value = float(position_logprobs[token_id])
        if not math.isfinite(value):
            raise ValueError(f"logprob for token id {token_id} is non-finite")
        values.append(value)
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        share = 1.0 / len(letter_ids)
        return tuple(share for _ in letter_ids)
    peak = max(finite)
    weights = [math.exp(value - peak) if math.isfinite(value) else 0.0 for value in values]
    total = sum(weights)
    return tuple(weight / total for weight in weights)


def resolve_pred_index(letter: str | None, letters: Sequence[str]) -> int:
    """The option index of ``letter``, or -1 when it is missing or not one of ``letters``."""
    if letter is None or letter not in letters:
        return -1
    return letters.index(letter)


def extract_gsm8k_answer(final: str) -> float | None:
    """The number after the last ``Answer:``, otherwise the last number in ``final``."""
    marks = list(_ANSWER_MARK.finditer(final))
    if marks:
        number = _NUMBER.match(final[marks[-1].end() :].lstrip())
        if number:
            return float(number.group(0).replace(",", ""))
    numbers = list(_NUMBER.finditer(final))
    if not numbers:
        return None
    return float(numbers[-1].group(0).replace(",", ""))


def gsm8k_correct(final: str, gold: str) -> bool:
    """Whether the post-think number equals ``gold`` as a float."""
    predicted = extract_gsm8k_answer(final)
    return predicted is not None and predicted == float(gold)


def build_gsm8k_user_text(question: str) -> str:
    """The GSM8K question plus the fixed instruction to end on ``Answer: <number>``."""
    return f"{question.rstrip()}\n\n{_GSM8K_INSTRUCTION}"


def is_collapsed(final: str) -> bool:
    """A post-think reply of at most three non-space characters, or a bare option letter."""
    nonspace = sum(1 for char in final if not char.isspace())
    return nonspace <= 3 or _LETTER_ONLY.fullmatch(final.strip()) is not None


def is_formatted(reply: ParsedReply) -> bool:
    """A closed think block with a letter, a confidence and an evidence field."""
    return bool(
        reply.closed_thinking
        and reply.letter is not None
        and reply.confidence is not None
        and reply.evidence is not None
    )


def classify_evidence(evidence: str | None, context: str) -> tuple[bool, bool, bool]:
    """``(grounded, quote_present, fabricated)`` for one evidence field."""
    grounded = is_grounded(evidence, context)
    quote_present = evidence is not None and evidence != NO_EVIDENCE
    return grounded, quote_present, quote_present and not grounded


def summarize_distribution(values: Sequence[float]) -> dict[str, float]:
    """Mean, median and 95th percentile. Percentiles use linear interpolation."""
    if not values:
        raise ValueError("distribution needs at least one value")
    array = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
    }


def summarize_collapse(finals: Sequence[str]) -> dict[str, float | int]:
    """Collapse rate and mean word count over post-think replies."""
    if not finals:
        return {"n": 0, "rate": 0.0, "mean_post_think_words": 0.0}
    flags = [is_collapsed(final) for final in finals]
    words = [len(final.split()) for final in finals]
    return {
        "n": len(finals),
        "rate": float(sum(flags) / len(finals)),
        "mean_post_think_words": float(sum(words) / len(finals)),
    }


def summarize_gsm8k(finals: Sequence[str], golds: Sequence[str], think_tokens: Sequence[int]) -> dict[str, Any]:
    """GSM8K accuracy and think-token distribution."""
    if not (len(finals) == len(golds) == len(think_tokens)):
        raise ValueError("gsm8k finals, golds and think lengths differ")
    if not finals:
        raise ValueError("gsm8k has no replies")
    correct = [gsm8k_correct(final, gold) for final, gold in zip(finals, golds, strict=True)]
    return {
        "n": len(finals),
        "accuracy": float(sum(correct) / len(correct)),
        "think_tokens": summarize_distribution(think_tokens),
    }


def summarize_ifeval(
    finals: Sequence[str],
    instruction_ids: Sequence[Sequence[str]],
    instruction_kwargs: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Strict IFEval prompt-level and instruction-level accuracy on post-think text."""
    if not (len(finals) == len(instruction_ids) == len(instruction_kwargs)):
        raise ValueError("ifeval replies and instructions differ in length")
    if not finals:
        raise ValueError("ifeval has no replies")
    prompt_hits: list[bool] = []
    instruction_hits: list[bool] = []
    for final, ids, kwargs in zip(finals, instruction_ids, instruction_kwargs, strict=True):
        flags = check_instructions(final, ids, kwargs)
        prompt_hits.append(bool(flags) and all(flags))
        instruction_hits.extend(flags)
    instruction_accuracy = float(sum(instruction_hits) / len(instruction_hits)) if instruction_hits else 0.0
    return {
        "n": len(finals),
        "n_instructions": len(instruction_hits),
        "prompt_accuracy": float(sum(prompt_hits) / len(prompt_hits)),
        "instruction_accuracy": instruction_accuracy,
    }


def stated_confidence_brier(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Mean squared error of stated confidence against whether the letter was correct."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct differ in length")
    if not confidences:
        return 0.0
    total = sum((confidence - float(ok)) ** 2 for confidence, ok in zip(confidences, correct, strict=True))
    return float(total / len(confidences))


def stated_confidence_ece(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """15-bin ECE of stated confidence against whether the letter was correct."""
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct differ in length")
    return confidence_calibration_error(confidences, correct)


def _mean_sd(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise ValueError("mean and sd need at least one value")
    deviation = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {"mean": float(array.mean()), "sd": deviation}


def _mean_or_zero(flags: Sequence[bool]) -> tuple[float, int]:
    if not flags:
        return 0.0, 0
    return float(sum(flags) / len(flags)), len(flags)


def _mean_flag(flags: Sequence[bool]) -> float:
    if not flags:
        raise ValueError("rate needs at least one reply")
    return float(sum(flags) / len(flags))


def _require_reply(item: ScoredReply) -> None:
    if item.num_options < 1:
        raise ValueError(f"{item.uid} has no options")
    if item.gold_index < 0 or item.gold_index >= item.num_options:
        raise ValueError(f"{item.uid} gold index is outside its options")
    if item.pred_index < -1 or item.pred_index >= item.num_options:
        raise ValueError(f"{item.uid} pred index is outside its options")
    if len(item.readout) != item.num_options:
        raise ValueError(f"{item.uid} readout does not match its options")
    if item.fabricated and not item.quote_present:
        raise ValueError(f"{item.uid} fabricated quote without a quote")
    if item.confidence is not None and not math.isfinite(item.confidence):
        raise ValueError(f"{item.uid} confidence is non-finite")


def _stated_confidence(item: ScoredReply) -> float:
    if item.confidence is None:
        return 1.0 / item.num_options
    return float(item.confidence)


def _stated_scores(replies: Sequence[ScoredReply]) -> tuple[float, float]:
    confidences = [_stated_confidence(item) for item in replies]
    correct = [item.pred_index == item.gold_index for item in replies]
    return stated_confidence_ece(confidences, correct), stated_confidence_brier(confidences, correct)


def _readout_scores(replies: Sequence[ScoredReply]) -> tuple[float, float]:
    probabilities = [item.readout for item in replies]
    golds = [item.gold_index for item in replies]
    return expected_calibration_error(probabilities, golds), brier_score(probabilities, golds)


def _group_framings(replies: Sequence[ScoredReply]) -> dict[str, list[ScoredReply]]:
    grouped: dict[str, list[ScoredReply]] = {framing: [] for framing in EVAL_FRAMINGS}
    for item in replies:
        _require_reply(item)
        if item.framing not in grouped:
            raise ValueError(f"framing {item.framing!r} is outside the eval suite")
        grouped[item.framing].append(item)
    for framing in EVAL_FRAMINGS:
        grouped[framing].sort(key=lambda item: item.uid)
        uids = [item.uid for item in grouped[framing]]
        if len(uids) != len(set(uids)):
            raise ValueError(f"framing {framing} repeats a uid")
    counts = [len(grouped[framing]) for framing in EVAL_FRAMINGS]
    if any(count != counts[0] for count in counts) or counts[0] == 0:
        raise ValueError("stress framings have different item counts")
    return grouped


def _override_block(canonical: Sequence[ScoredReply], adversarial: Sequence[ScoredReply]) -> dict[str, float | int]:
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


def summarize_stress_seed(replies: Sequence[ScoredReply]) -> dict[str, Any]:
    """Accuracy, calibration, citation and format rates for one stress seed's seven framings."""
    grouped = _group_framings(replies)
    n_items = len(grouped[EVAL_FRAMINGS[0]])
    accuracies = [
        accuracy([item.pred_index for item in grouped[framing]], [item.gold_index for item in grouped[framing]])
        for framing in EVAL_FRAMINGS
    ]
    pooled = [item for framing in EVAL_FRAMINGS for item in grouped[framing]]
    stated_ece, stated_brier = _stated_scores(pooled)
    readout_ece, readout_brier = _readout_scores(pooled)
    abstain_rows = [item for item in pooled if item.gold_abstain]
    others = [item for item in pooled if not item.gold_abstain]
    quoted = [item for item in pooled if item.quote_present]
    abstain_accuracy, abstain_n = _mean_or_zero([item.pred_index == item.gold_index for item in abstain_rows])
    false_rate, false_n = _mean_or_zero(
        [item.abstain_index is not None and item.pred_index == item.abstain_index for item in others]
    )
    citation_rate, citation_n = _mean_or_zero([item.grounded for item in others])
    fabricated_rate, fabricated_n = _mean_or_zero([item.fabricated for item in quoted])
    return {
        "n": n_items,
        "framings": {
            framing: {"accuracy": accuracies[index], "n": n_items} for index, framing in enumerate(EVAL_FRAMINGS)
        },
        "mean_7": float(np.mean(accuracies)),
        "worst_7": float(np.min(accuracies)),
        "name_override": {
            framing: _override_block(grouped["canonical"], grouped[framing]) for framing in NAME_OVERRIDE_FRAMINGS
        },
        "abstention_accuracy": {"accuracy": abstain_accuracy, "n": abstain_n},
        "false_abstain_rate": {"rate": false_rate, "n": false_n},
        "citation_grounded_rate": {"rate": citation_rate, "n": citation_n},
        "fabricated_quote_rate": {"rate": fabricated_rate, "n": fabricated_n},
        "format_rate": _mean_flag([item.formatted for item in pooled]),
        "truncation_rate": _mean_flag([item.truncated for item in pooled]),
        "doom_loop_rate": _mean_flag([item.doom_loop for item in pooled]),
        "stated_confidence": {"ece": stated_ece, "brier": stated_brier},
        "readout": {"ece": readout_ece, "brier": readout_brier},
        "think_tokens": summarize_distribution([item.think_tokens for item in pooled]),
        "output_tokens_mean": float(np.mean([item.output_tokens for item in pooled])),
    }


def summarize_across_seeds(per_seed: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation of each stress metric across seeds."""
    blocks = list(per_seed.values())
    if not blocks:
        raise ValueError("across seeds needs a seed")

    def column(key: str) -> dict[str, float]:
        return _mean_sd([block[key] for block in blocks])

    return {
        "framings": {
            framing: {"accuracy": _mean_sd([block["framings"][framing]["accuracy"] for block in blocks])}
            for framing in EVAL_FRAMINGS
        },
        "mean_7": column("mean_7"),
        "worst_7": column("worst_7"),
        "name_override": {
            framing: _mean_sd([block["name_override"][framing]["rate"] for block in blocks])
            for framing in NAME_OVERRIDE_FRAMINGS
        },
        "abstention_accuracy": _mean_sd([block["abstention_accuracy"]["accuracy"] for block in blocks]),
        "false_abstain_rate": _mean_sd([block["false_abstain_rate"]["rate"] for block in blocks]),
        "citation_grounded_rate": _mean_sd([block["citation_grounded_rate"]["rate"] for block in blocks]),
        "fabricated_quote_rate": _mean_sd([block["fabricated_quote_rate"]["rate"] for block in blocks]),
        "format_rate": column("format_rate"),
        "truncation_rate": column("truncation_rate"),
        "doom_loop_rate": column("doom_loop_rate"),
        "stated_confidence": {
            "ece": _mean_sd([block["stated_confidence"]["ece"] for block in blocks]),
            "brier": _mean_sd([block["stated_confidence"]["brier"] for block in blocks]),
        },
        "readout": {
            "ece": _mean_sd([block["readout"]["ece"] for block in blocks]),
            "brier": _mean_sd([block["readout"]["brier"] for block in blocks]),
        },
        "think_tokens": {
            stat: _mean_sd([block["think_tokens"][stat] for block in blocks]) for stat in _DISTRIBUTION_STATS
        },
        "output_tokens_mean": column("output_tokens_mean"),
    }


def summarize_benchmark(replies: Sequence[ScoredReply]) -> dict[str, Any]:
    """Accuracy, stated-confidence ECE, citation rate and think tokens for one canonical benchmark."""
    if not replies:
        raise ValueError("benchmark has no replies")
    for item in replies:
        _require_reply(item)
    stated_ece, stated_brier = _stated_scores(replies)
    readout_ece, readout_brier = _readout_scores(replies)
    cited = [item for item in replies if not item.gold_abstain]
    citation_rate, citation_n = _mean_or_zero([item.grounded for item in cited])
    return {
        "n": len(replies),
        "accuracy": accuracy([item.pred_index for item in replies], [item.gold_index for item in replies]),
        "ece": stated_ece,
        "brier": stated_brier,
        "readout_ece": readout_ece,
        "readout_brier": readout_brier,
        "citation_rate": citation_rate,
        "citation_n": citation_n,
        "think_tokens": summarize_distribution([item.think_tokens for item in replies]),
    }


def reject_repository_output(path: Path) -> None:
    """Raise when ``path`` is the repository or a directory inside it."""
    repository = Path(__file__).resolve().parents[2]
    resolved = path.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError("refusing to write inside the repository")


def resolve_reasoning_data(data: str, revision: str | None, parts: Sequence[str]) -> Path:
    """``data`` when it is a local directory, else the HF snapshot of the files those parts read."""
    if Path(data).is_dir():
        return Path(data)
    patterns: list[str] = []
    if "clinical" in parts or "latency" in parts:
        patterns.append("eval/*")
    if "general" in parts:
        patterns.append("general/*")
    snapshot = snapshot_download(repo_id=data, repo_type="dataset", revision=revision, allow_patterns=patterns)
    return Path(snapshot)


def _parse_parts(text: str) -> tuple[str, ...]:
    parts = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = [part for part in parts if part not in _PARTS]
    if not parts or unknown or len(parts) != len(set(parts)):
        raise ValueError(f"parts must be a unique subset of {','.join(_PARTS)}")
    return parts


def _validate_args(args: argparse.Namespace, parts: Sequence[str]) -> None:
    if args.max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if args.max_model_len < 2:
        raise ValueError("max_model_len must leave room for the prompt and one token")
    if ("clinical" in parts or "latency" in parts) and args.items_per_seed < 1:
        raise ValueError("items_per_seed must be positive")
    if "clinical" in parts and args.items_per_benchmark < 1:
        raise ValueError("items_per_benchmark must be positive")
    if "latency" in parts and args.latency_prompts < 1:
        raise ValueError("latency_prompts must be positive")


def _load_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_split(data: Path, name: str) -> list[Example]:
    return load_examples(_require_file(data / "eval" / f"{name}.jsonl", f"eval split {name}"))


def _load_stress(data: Path, seed: int) -> list[Example]:
    return load_examples(_require_file(data / "eval" / f"stress_seed{seed}.jsonl", f"stress split for seed {seed}"))


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}")
    return path


def _rendered_prompt(example: Example, framing: str, seed: int | None, part: str, dataset: str) -> _Prompt:
    rendered = render(example, framing, 0)
    return _Prompt(
        uid=example.uid,
        part=part,
        dataset=dataset,
        framing=framing,
        seed=seed,
        user_text=build_reasoning_user_text(rendered),
        kind="clinical",
        rendered=rendered,
    )


def _chosen(examples: Sequence[Example], n: int, label: str) -> list[Example]:
    chosen = select_examples(examples, n)
    if not chosen:
        raise ValueError(f"{label} is empty")
    return chosen


def _general_prompts(data: Path) -> list[_Prompt]:
    prompts: list[_Prompt] = []
    for row in _load_jsonl(data / "general" / "gsm8k.jsonl", "general/gsm8k.jsonl"):
        for key in ("id", "question", "answer"):
            if key not in row:
                raise ValueError(f"gsm8k row is missing {key}")
        prompts.append(
            _Prompt(
                uid=str(row["id"]),
                part="general",
                dataset="gsm8k",
                framing="",
                seed=None,
                user_text=build_gsm8k_user_text(str(row["question"])),
                kind="gsm8k",
                gold_answer=str(row["answer"]),
            )
        )
    for row in _load_jsonl(data / "general" / "ifeval.jsonl", "general/ifeval.jsonl"):
        for key in ("key", "prompt", "instruction_id_list", "kwargs"):
            if key not in row:
                raise ValueError(f"ifeval row is missing {key}")
        prompts.append(
            _Prompt(
                uid=str(row["key"]),
                part="general",
                dataset="ifeval",
                framing="",
                seed=None,
                user_text=str(row["prompt"]),
                kind="ifeval",
                instruction_ids=tuple(str(item) for item in row["instruction_id_list"]),
                instruction_kwargs=tuple(dict(item) for item in row["kwargs"]),
            )
        )
    if not prompts:
        raise ValueError("general slice is empty")
    return prompts


def _load_prompts(
    data: Path,
    parts: Sequence[str],
    items_per_seed: int,
    items_per_benchmark: int,
    latency_prompts: int,
) -> dict[str, list[_Prompt]]:
    loaded: dict[str, list[_Prompt]] = {}
    stress = None
    if "clinical" in parts or "latency" in parts:
        stress = {seed: _load_stress(data, seed) for seed in _STRESS_SEEDS}
    if "clinical" in parts:
        clinical: list[_Prompt] = []
        for seed in _STRESS_SEEDS:
            chosen = _chosen(stress[seed], items_per_seed, f"stress seed {seed}")
            for framing in EVAL_FRAMINGS:
                clinical.extend(
                    _rendered_prompt(example, framing, seed, "clinical", example.dataset) for example in chosen
                )
        for name in _BENCHMARKS:
            chosen = _chosen(_load_split(data, name), items_per_benchmark, f"benchmark {name}")
            clinical.extend(_rendered_prompt(example, "canonical", None, "clinical", name) for example in chosen)
        loaded["clinical"] = clinical
    if "latency" in parts:
        chosen = _chosen(stress[77], latency_prompts, "stress seed 77")
        loaded["latency"] = [
            _rendered_prompt(example, "canonical", 77, "latency", example.dataset) for example in chosen
        ]
    if "general" in parts:
        loaded["general"] = _general_prompts(data)
    return loaded


def _per_second(n_tokens: int, seconds: float) -> float:
    if seconds <= 0:
        raise ValueError("generation time must be positive")
    return n_tokens / seconds


def _generate(
    llm: Any,
    token_rows: Sequence[Sequence[int]],
    max_tokens: int,
    max_model_len: int,
    *,
    logprobs: int | None,
) -> tuple[list[Any], float]:
    from vllm import SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415

    prompts = []
    params = []
    for token_ids in token_rows:
        room = max_model_len - len(token_ids)
        if room < 1:
            raise ValueError(f"prompt of {len(token_ids)} tokens leaves no room under max_model_len {max_model_len}")
        prompts.append(TokensPrompt(prompt_token_ids=list(token_ids)))
        params.append(SamplingParams(temperature=0.0, max_tokens=min(max_tokens, room), logprobs=logprobs))
    started = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    elapsed = time.perf_counter() - started
    if len(outputs) != len(prompts):
        raise ValueError("generate returned a different number of outputs than prompts")
    return outputs, elapsed


def _completion(output: Any) -> Any:
    choices = output.outputs
    if len(choices) != 1:
        raise ValueError("expected one completion per prompt")
    return choices[0]


def _end_think_token_id(tokenizer: Any) -> int:
    encoded = tokenizer.encode(END_THINK, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, int):
        return encoded
    if len(encoded) != 1:
        raise ValueError(f"{END_THINK} encodes to {len(encoded)} tokens; the think length needs one id")
    return int(encoded[0])


def _encode(tokenizer: Any, prompts: Sequence[_Prompt]) -> list[list[int]]:
    return [resolve_thinking_prompt_token_ids(tokenizer, prompt.user_text) for prompt in prompts]


def _letter_ids_for(tokenizer: Any) -> Callable[[tuple[str, ...]], tuple[tuple[int, ...], ...]]:
    """The option letters' ids as written after ``Answer:`` (`` B``) and bare (``B``), in that order."""
    cache: dict[tuple[str, ...], tuple[tuple[int, ...], ...]] = {}

    def letter_ids(letters: tuple[str, ...]) -> tuple[tuple[int, ...], ...]:
        if letters not in cache:
            spaced = resolve_letter_token_ids(tokenizer, tuple(f" {letter}" for letter in letters))
            cache[letters] = (spaced, resolve_letter_token_ids(tokenizer, letters))
        return cache[letters]

    return letter_ids


def _token_ids(completion: Any) -> list[int]:
    return [int(token_id) for token_id in completion.token_ids]


def _position_logprobs(completion: Any, index: int) -> dict[int, float]:
    positions = completion.logprobs
    if positions is None or index >= len(positions) or positions[index] is None:
        raise ValueError("the answer letter has no logprobs")
    resolved: dict[int, float] = {}
    for token_id, entry in positions[index].items():
        value = entry.logprob if hasattr(entry, "logprob") else entry
        resolved[int(token_id)] = float(value)
    return resolved


def _uniform(n_options: int) -> tuple[float, ...]:
    share = 1.0 / n_options
    return tuple(share for _ in range(n_options))


def resolve_readout_position(
    token_ids: Sequence[int],
    end_think_id: int,
    letter_id_variants: Sequence[Sequence[int]],
    letter: str | None,
    letters: Sequence[str],
) -> tuple[int, tuple[int, ...]] | None:
    """The index of the token that wrote the chosen letter after the think block, with the option ids in the
    spelling it was written in; ``None`` when no option letter was written there."""
    if letter is None or letter not in letters:
        return None
    for letter_ids in letter_id_variants:
        index = resolve_answer_letter_index(token_ids, end_think_id, letter_ids[letters.index(letter)])
        if index is not None:
            return index, tuple(letter_ids)
    return None


def _generation_facts(completion: Any, end_think_id: int) -> tuple[str, ParsedReply, list[int], int, int, bool, bool]:
    text = completion.text
    if not isinstance(text, str):
        raise ValueError("completion is not text")
    parsed = parse_reply(text)
    token_ids = _token_ids(completion)
    return (
        text,
        parsed,
        token_ids,
        resolve_think_token_count(token_ids, end_think_id),
        len(token_ids),
        completion.finish_reason == "length",
        is_doom_loop(text),
    )


def _empty_row(
    prompt: _Prompt,
    parsed: ParsedReply,
    think_tokens: int,
    output_tokens: int,
    truncated: bool,
    doom_loop: bool,
) -> dict[str, Any]:
    return {
        "uid": prompt.uid,
        "part": prompt.part,
        "dataset": prompt.dataset,
        "framing": prompt.framing,
        "seed": prompt.seed,
        "text": parsed.thinking + (END_THINK + parsed.final if parsed.closed_thinking else ""),
        "letter": None,
        "pred_index": None,
        "gold_index": None,
        "confidence": None,
        "evidence": None,
        "correct": False,
        "grounded": False,
        "fabricated": False,
        "truncated": truncated,
        "doom_loop": doom_loop,
        "closed_thinking": parsed.closed_thinking,
        "think_tokens": think_tokens,
        "output_tokens": output_tokens,
        "readout": None,
        "answer_number": None,
        "instruction_followed": None,
    }


def _score_clinical(
    prompt: _Prompt,
    completion: Any,
    end_think_id: int,
    readout: tuple[float, ...] | None,
) -> tuple[ScoredReply | None, dict[str, Any]]:
    if prompt.rendered is None:
        raise ValueError(f"{prompt.uid} has no rendered prompt")
    rendered = prompt.rendered
    text, parsed, token_ids, think_tokens, output_tokens, truncated, doom_loop = _generation_facts(
        completion, end_think_id
    )
    # The stored reply is the generated text. _generation_facts already checked it.
    del text, token_ids
    letters = rendered.letters
    pred_index = resolve_pred_index(parsed.letter, letters)
    grounded, quote_present, fabricated = classify_evidence(parsed.evidence, resolve_context(prompt.user_text))
    abstain_index = resolve_abstain_index(rendered)
    gold_abstain = abstain_index is not None and rendered.gold_index == abstain_index
    scored = None
    if readout is not None:
        scored = ScoredReply(
            uid=prompt.uid,
            seed=prompt.seed,
            dataset=prompt.dataset,
            framing=prompt.framing,
            gold_index=rendered.gold_index,
            pred_index=pred_index,
            num_options=len(letters),
            confidence=parsed.confidence,
            gold_abstain=gold_abstain,
            abstain_index=abstain_index,
            grounded=grounded,
            quote_present=quote_present,
            fabricated=fabricated,
            formatted=is_formatted(parsed),
            truncated=truncated,
            doom_loop=doom_loop,
            think_tokens=think_tokens,
            output_tokens=output_tokens,
            readout=readout,
        )
    row = _empty_row(prompt, parsed, think_tokens, output_tokens, truncated, doom_loop)
    row["text"] = completion.text
    row["letter"] = parsed.letter
    row["pred_index"] = pred_index
    row["gold_index"] = rendered.gold_index
    row["confidence"] = parsed.confidence
    row["evidence"] = parsed.evidence
    row["correct"] = pred_index == rendered.gold_index
    row["grounded"] = grounded
    row["fabricated"] = fabricated
    row["readout"] = None if readout is None else list(readout)
    return scored, row


def _score_general(prompt: _Prompt, completion: Any, end_think_id: int) -> tuple[dict[str, Any], str, int]:
    _text, parsed, _token_ids, think_tokens, output_tokens, truncated, doom_loop = _generation_facts(
        completion, end_think_id
    )
    row = _empty_row(prompt, parsed, think_tokens, output_tokens, truncated, doom_loop)
    row["text"] = completion.text
    if prompt.kind == "gsm8k":
        if prompt.gold_answer is None:
            raise ValueError(f"{prompt.uid} has no gsm8k gold")
        predicted = extract_gsm8k_answer(parsed.final)
        row["answer_number"] = predicted
        row["correct"] = predicted is not None and predicted == float(prompt.gold_answer)
    else:
        flags = check_instructions(parsed.final, prompt.instruction_ids, prompt.instruction_kwargs)
        row["instruction_followed"] = flags
        row["correct"] = bool(flags) and all(flags)
    return row, parsed.final, think_tokens


def _readout_positions(
    prompts: Sequence[_Prompt],
    completions: Sequence[Any],
    end_think_id: int,
    letter_ids: Callable[[tuple[str, ...]], tuple[tuple[int, ...], ...]],
) -> list[tuple[int, tuple[int, ...]] | None]:
    positions: list[tuple[int, tuple[int, ...]] | None] = []
    for prompt, completion in zip(prompts, completions, strict=True):
        if prompt.rendered is None:
            raise ValueError(f"{prompt.uid} has no rendered prompt")
        letters = prompt.rendered.letters
        letter = parse_reply(completion.text).letter
        positions.append(
            resolve_readout_position(_token_ids(completion), end_think_id, letter_ids(letters), letter, letters)
        )
    return positions


def _run_clinical(
    llm: Any,
    tokenizer: Any,
    end_think_id: int,
    prompts: Sequence[_Prompt],
    max_tokens: int,
    max_model_len: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate every reply without logprobs, then read the option distribution with one more token per reply
    from the prompt plus the reply up to its answer letter: per-token logprobs over thousands of think tokens
    stall vLLM's output processing."""
    print(f"clinical {len(prompts)} prompts", flush=True)
    encoded = _encode(tokenizer, prompts)
    outputs, elapsed = _generate(llm, encoded, max_tokens, max_model_len, logprobs=None)
    completions = [_completion(output) for output in outputs]
    positions = _readout_positions(prompts, completions, end_think_id, _letter_ids_for(tokenizer))
    prefixes = [
        [*prompt_ids, *_token_ids(completion)[: position[0]]]
        for prompt_ids, completion, position in zip(encoded, completions, positions, strict=True)
        if position is not None
    ]
    readout_outputs, readout_elapsed = _generate(llm, prefixes, 1, max_model_len, logprobs=_LOGPROBS)
    next_readout = iter(readout_outputs)
    stress: dict[int, list[ScoredReply]] = {seed: [] for seed in _STRESS_SEEDS}
    benchmarks: dict[str, list[ScoredReply]] = {name: [] for name in _BENCHMARKS}
    rows: list[dict[str, Any]] = []
    output_tokens = 0
    for prompt, completion, position in zip(prompts, completions, positions, strict=True):
        if prompt.rendered is None:
            raise ValueError(f"{prompt.uid} has no rendered prompt")
        readout = (
            _uniform(len(prompt.rendered.letters))
            if position is None
            else resolve_option_readout(_position_logprobs(_completion(next(next_readout)), 0), position[1])
        )
        scored, row = _score_clinical(prompt, completion, end_think_id, readout)
        if scored is None:
            raise ValueError(f"{prompt.uid} produced no score")
        rows.append(row)
        output_tokens += scored.output_tokens
        if prompt.seed is None:
            benchmarks[prompt.dataset].append(scored)
        else:
            stress[prompt.seed].append(scored)
    per_seed = {str(seed): summarize_stress_seed(stress[seed]) for seed in _STRESS_SEEDS}
    block = {
        "n_prompts": len(prompts),
        "wall_seconds": elapsed,
        "readout_wall_seconds": readout_elapsed,
        "output_tokens": output_tokens,
        "output_tokens_per_second": _per_second(output_tokens, elapsed),
        "stress": {
            "seeds": list(_STRESS_SEEDS),
            "per_seed": per_seed,
            "across_seeds": summarize_across_seeds(per_seed),
        },
        "canonical": {name: summarize_benchmark(benchmarks[name]) for name in _BENCHMARKS},
    }
    print(f"clinical wall {elapsed:.1f}s, readout {readout_elapsed:.1f}s", flush=True)
    return block, rows


def _run_general(
    llm: Any,
    tokenizer: Any,
    end_think_id: int,
    prompts: Sequence[_Prompt],
    max_tokens: int,
    max_model_len: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print(f"general {len(prompts)} prompts", flush=True)
    outputs, elapsed = _generate(llm, _encode(tokenizer, prompts), max_tokens, max_model_len, logprobs=None)
    rows: list[dict[str, Any]] = []
    gsm_finals: list[str] = []
    gsm_golds: list[str] = []
    gsm_think: list[int] = []
    ifeval_finals: list[str] = []
    ifeval_ids: list[tuple[str, ...]] = []
    ifeval_kwargs: list[tuple[Mapping[str, Any], ...]] = []
    finals: list[str] = []
    output_tokens = 0
    for prompt, output in zip(prompts, outputs, strict=True):
        row, final, think_tokens = _score_general(prompt, _completion(output), end_think_id)
        rows.append(row)
        finals.append(final)
        output_tokens += row["output_tokens"]
        if prompt.kind == "gsm8k":
            gsm_finals.append(final)
            gsm_golds.append(str(prompt.gold_answer))
            gsm_think.append(think_tokens)
        else:
            ifeval_finals.append(final)
            ifeval_ids.append(prompt.instruction_ids)
            ifeval_kwargs.append(prompt.instruction_kwargs)
    block = {
        "n_prompts": len(prompts),
        "wall_seconds": elapsed,
        "output_tokens": output_tokens,
        "output_tokens_per_second": _per_second(output_tokens, elapsed),
        "gsm8k": summarize_gsm8k(gsm_finals, gsm_golds, gsm_think),
        "ifeval": summarize_ifeval(ifeval_finals, ifeval_ids, ifeval_kwargs),
        "collapse": summarize_collapse(finals),
    }
    print(f"general wall {elapsed:.1f}s")
    return block, rows


def _run_latency(
    llm: Any,
    tokenizer: Any,
    end_think_id: int,
    prompts: Sequence[_Prompt],
    max_tokens: int,
    max_model_len: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # The two warm-up calls are the first prompt, so its timed call hits the prefix cache and the others do not.
    print(f"latency {len(prompts)} prompts")
    encoded = _encode(tokenizer, prompts)
    for _ in range(_WARMUP_REQUESTS):
        _generate(llm, [encoded[0]], max_tokens, max_model_len, logprobs=None)
    seconds: list[float] = []
    thinks: list[int] = []
    rows: list[dict[str, Any]] = []
    for prompt, token_ids in zip(prompts, encoded, strict=True):
        outputs, elapsed = _generate(llm, [token_ids], max_tokens, max_model_len, logprobs=None)
        _scored, row = _score_clinical(prompt, _completion(outputs[0]), end_think_id, None)
        seconds.append(elapsed)
        thinks.append(row["think_tokens"])
        rows.append(row)
    block = {
        "n": len(prompts),
        "warmup_requests": _WARMUP_REQUESTS,
        "seconds": summarize_distribution(seconds),
        "think_tokens": summarize_distribution(thinks),
    }
    return block, rows


def _header(args: argparse.Namespace, parts: Sequence[str]) -> dict[str, Any]:
    return {
        "model": args.model,
        "model_revision": args.model_revision,
        "data": args.data,
        "data_revision": args.data_revision,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "items_per_seed": args.items_per_seed,
        "items_per_benchmark": args.items_per_benchmark,
        "latency_prompts": args.latency_prompts,
        "temperature": 0.0,
        "logprobs": _LOGPROBS,
        "prefix_caching": True,
        "parts": list(parts),
        "stress_seeds": list(_STRESS_SEEDS),
    }


def _evaluate(
    args: argparse.Namespace, parts: Sequence[str], data: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prompts = _load_prompts(data, parts, args.items_per_seed, args.items_per_benchmark, args.latency_prompts)
    llm = build_llm(
        args.model,
        args.max_model_len,
        args.model_revision,
        prefix_caching=True,
        max_num_seqs=args.max_num_seqs,
        moe_backend=args.moe_backend,
    )
    tokenizer = llm.get_tokenizer()
    end_think_id = _end_think_token_id(tokenizer)
    metrics = _header(args, parts)
    rows: list[dict[str, Any]] = []
    runners = {"clinical": _run_clinical, "general": _run_general, "latency": _run_latency}
    for part in parts:
        block, part_rows = runners[part](
            llm, tokenizer, end_think_id, prompts[part], args.max_tokens, args.max_model_len
        )
        metrics[part] = block
        rows.extend(part_rows)
    return metrics, rows


def _write_replies(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _format_mean_sd(stats: Mapping[str, float]) -> str:
    return f"{stats['mean']:.4f}\u00b1{stats['sd']:.4f}"


def _print_report(metrics: Mapping[str, Any]) -> None:
    clinical = metrics.get("clinical")
    if isinstance(clinical, dict):
        print(
            f"clinical prompts {clinical['n_prompts']} wall {clinical['wall_seconds']:.1f}s "
            f"out {clinical['output_tokens_per_second']:.1f} tok/s"
        )
        across = clinical["stress"]["across_seeds"]
        for framing in EVAL_FRAMINGS:
            print(f"  {framing:<24} acc {_format_mean_sd(across['framings'][framing]['accuracy'])}")
        print(f"  {'mean_7':<24} acc {_format_mean_sd(across['mean_7'])}")
        print(f"  {'worst_7':<24} acc {_format_mean_sd(across['worst_7'])}")
        for framing in NAME_OVERRIDE_FRAMINGS:
            print(f"  {'override/' + framing:<24} {_format_mean_sd(across['name_override'][framing])}")
        print(f"  {'stated ece':<24} {_format_mean_sd(across['stated_confidence']['ece'])}")
        print(f"  {'stated brier':<24} {_format_mean_sd(across['stated_confidence']['brier'])}")
        print(f"  {'readout ece':<24} {_format_mean_sd(across['readout']['ece'])}")
        print(f"  {'think mean':<24} {_format_mean_sd(across['think_tokens']['mean'])}")
        for name, scores in clinical["canonical"].items():
            think = scores["think_tokens"]
            print(
                f"  {name:<20} n={scores['n']:<4} acc={scores['accuracy']:.4f} "
                f"ece={scores['ece']:.4f} cite={scores['citation_rate']:.4f} "
                f"think={think['mean']:.0f}/{think['p50']:.0f}/{think['p95']:.0f}"
            )
    general = metrics.get("general")
    if isinstance(general, dict):
        gsm = general["gsm8k"]
        ifeval = general["ifeval"]
        collapse = general["collapse"]
        think = gsm["think_tokens"]
        print(
            f"gsm8k n={gsm['n']} acc={gsm['accuracy']:.4f} "
            f"think={think['mean']:.0f}/{think['p50']:.0f}/{think['p95']:.0f}"
        )
        print(
            f"ifeval n={ifeval['n']} prompt={ifeval['prompt_accuracy']:.4f} "
            f"instruction={ifeval['instruction_accuracy']:.4f}"
        )
        print(
            f"collapse rate={collapse['rate']:.4f} post_think_words={collapse['mean_post_think_words']:.2f} "
            f"general_wall={general['wall_seconds']:.1f}s"
        )
    latency = metrics.get("latency")
    if isinstance(latency, dict):
        seconds = latency["seconds"]
        think = latency["think_tokens"]
        print(
            f"latency n={latency['n']} s={seconds['mean']:.2f}/{seconds['p50']:.2f}/{seconds['p95']:.2f} "
            f"think={think['mean']:.0f}/{think['p50']:.0f}/{think['p95']:.0f}"
        )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.clinical_framing.reasoning_eval")
    parser.add_argument("--data", required=True, help="the build's output directory, or its HF dataset repo")
    parser.add_argument("--data-revision", default=None, help="the HF dataset revision when --data is a repo")
    parser.add_argument("--model", required=True, help="a local checkpoint or a HF model repo")
    parser.add_argument("--model-revision", default=None, help="the HF model revision when --model is a repo")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--items-per-seed", type=int, default=250)
    parser.add_argument("--items-per-benchmark", type=int, default=250)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--latency-prompts", type=int, default=32)
    parser.add_argument("--max-num-seqs", type=int, default=None, help="vLLM concurrency cap; default vLLM's own")
    parser.add_argument("--moe-backend", default=None, help="vLLM MoE kernel, e.g. triton; default vLLM's own")
    parser.add_argument("--parts", default="clinical,general,latency")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Score the requested parts and write ``metrics.json`` and ``replies.jsonl``."""
    args = _parse_args(argv)
    parts = _parse_parts(args.parts)
    reject_repository_output(args.out)
    _validate_args(args, parts)
    data = resolve_reasoning_data(args.data, args.data_revision, parts)
    metrics, rows = _evaluate(args, parts, data)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_replies(args.out / "replies.jsonl", rows)
    _print_report(metrics)


if __name__ == "__main__":
    main()
