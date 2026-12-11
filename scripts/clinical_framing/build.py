"""Write clinical-framing train, eval, and audit files from the public item pools."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from scripts.clinical_framing.contamination import MMLU_REVISION, drop_contaminated, load_mmlu_examples
from scripts.clinical_framing.framing import (
    EVAL_FRAMINGS,
    Example,
    RenderedPrompt,
    build_messages,
    render,
    resolve_training_renders,
    save_examples,
    write_json,
    write_jsonl,
)
from scripts.clinical_framing.sources.licenses import LICENSES
from scripts.clinical_framing.splits import (
    MAX_TRAIN_PROMPT_TOKENS,
    clip_training_contexts,
    load_all_splits,
    max_chat_prompt_tokens,
    select_ood_framing_subset,
)
from scripts.clinical_framing.tokenizer_audit import audit_tokenizer, load_tokenizer

EVAL_DATASETS = ("pubmedqa", "medhallu_hard", "healthcontradict", "nli4ct_p")
STRESS_SEEDS = (77, 78, 79)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write clinical-framing train, eval, and audit files.")
    parser.add_argument("--items", type=Path, required=True, help="Directory of item JSONL files.")
    parser.add_argument("--raw", type=Path, required=True, help="Directory of raw source files.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer directory.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory ($DATA).")
    return parser.parse_args(argv)


def _sft_row(rendered: RenderedPrompt) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": rendered.user_text},
            {"role": "assistant", "content": rendered.letters[rendered.gold_index]},
        ]
    }


def _grpo_row(example: Example, rendered: RenderedPrompt) -> dict[str, Any]:
    return {
        "uid": example.uid,
        "dataset": example.dataset,
        "framing": rendered.framing,
        "messages": build_messages(rendered),
        "letters": list(rendered.letters),
        "gold_index": rendered.gold_index,
    }


def _by_dataset(examples: list[Example]) -> dict[str, dict[str, Any]]:
    counts: dict[str, dict[str, Any]] = {}
    for example in examples:
        slot = counts.setdefault(example.dataset, {"count": 0, "labels": {}})
        slot["count"] += 1
        labels = slot["labels"]
        labels[example.gold] = labels.get(example.gold, 0) + 1
    return counts


def _attach_max(counts: dict[str, dict[str, Any]], maxima: dict[str, int]) -> None:
    for dataset, length in maxima.items():
        counts.setdefault(dataset, {"count": 0, "labels": {}})["max_prompt_tokens"] = length
    for slot in counts.values():
        slot.setdefault("max_prompt_tokens", 0)


def _eligible(examples: list[Example], dataset: str) -> list[Example]:
    return [example for example in examples if example.dataset == dataset and example.eligible]


def build_dataset(
    items_dir: str | Path,
    raw_dir: str | Path,
    tokenizer_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Build $DATA. Two calls with the same inputs write byte-identical files."""
    started = time.perf_counter()
    out = Path(out_dir)
    tokenizer = load_tokenizer(tokenizer_dir)
    tokenizer_report = audit_tokenizer(tokenizer)
    splits, leakage = load_all_splits(items_dir, raw_dir, tokenizer=tokenizer)
    train, train_lengths, clipped = clip_training_contexts(splits["train"], tokenizer)
    for length in train_lengths.values():
        if length > MAX_TRAIN_PROMPT_TOKENS:
            raise ValueError(f"training prompt is {length} tokens, above {MAX_TRAIN_PROMPT_TOKENS}")

    eval_sets = {dataset: _eligible(splits["test"], dataset) for dataset in EVAL_DATASETS}
    stress = {seed: select_ood_framing_subset(splits["test"], per_ds=250, seed=seed) for seed in STRESS_SEEDS}
    mmlu = load_mmlu_examples()
    eval_pool: list[Example] = [*splits["test"], *splits["val"]]
    for rows in stress.values():
        eval_pool.extend(rows)
    eval_pool.extend(mmlu)
    contamination_started = time.perf_counter()
    clean, near = drop_contaminated(train, eval_pool)
    contamination_seconds = time.perf_counter() - contamination_started
    near["mmlu_revision"] = MMLU_REVISION
    near["mmlu_rows"] = len(mmlu)

    canonical_rows: list[dict[str, Any]] = []
    binding_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    for example in clean:
        canonical, binding, grpo = resolve_training_renders(example.uid)
        if binding[0] == grpo[0]:
            raise ValueError(f"GRPO framing matches the SFT draw for {example.uid}")
        canonical_rows.append(_sft_row(render(example, canonical[0], canonical[1])))
        binding_rows.append(_sft_row(render(example, binding[0], binding[1])))
        grpo_rows.append(_grpo_row(example, render(example, grpo[0], grpo[1])))
    write_jsonl(out / "sft_canonical.jsonl", canonical_rows)
    write_jsonl(out / "sft_binding_invariant.jsonl", binding_rows)
    write_jsonl(out / "grpo_pool.jsonl", grpo_rows)
    for dataset, rows in eval_sets.items():
        save_examples(out / "eval" / f"{dataset}.jsonl", rows)
    for seed, rows in stress.items():
        save_examples(out / "eval" / f"stress_seed{seed}.jsonl", rows)
    save_examples(out / "eval" / "val.jsonl", splits["val"])
    save_examples(out / "eval" / "mmlu.jsonl", mmlu)

    train_max: dict[str, int] = {}
    for example in clean:
        train_max[example.dataset] = max(train_max.get(example.dataset, 0), train_lengths[example.uid])
    test_rows = [example for rows in eval_sets.values() for example in rows]
    test_max = max_chat_prompt_tokens(test_rows, tokenizer, EVAL_FRAMINGS)
    val_max = max_chat_prompt_tokens(splits["val"], tokenizer, EVAL_FRAMINGS)
    train_counts = _by_dataset(clean)
    val_counts = _by_dataset(splits["val"])
    test_counts = _by_dataset(test_rows)
    _attach_max(train_counts, train_max)
    _attach_max(val_counts, val_max)
    _attach_max(test_counts, test_max)
    loaded: dict[str, int] = {}
    for example in train:
        loaded[example.dataset] = loaded.get(example.dataset, 0) + 1
    ineligible: dict[str, int] = {}
    for example in splits["test"]:
        if not example.eligible:
            ineligible[example.dataset] = ineligible.get(example.dataset, 0) + 1
    stress_counts: dict[str, dict[str, int]] = {}
    for seed, rows in stress.items():
        per_dataset: dict[str, int] = {}
        for example in rows:
            per_dataset[example.dataset] = per_dataset.get(example.dataset, 0) + 1
        stress_counts[str(seed)] = per_dataset
    counts = {
        "train": train_counts,
        "val": val_counts,
        "test": test_counts,
        "train_loaded": loaded,
        "train_clipped_contexts": clipped,
        "test_ineligible": ineligible,
        "stress": stress_counts,
        "prompt_length": {
            "train": "max chat tokens over the canonical, binding-invariant, and GRPO renders",
            "eval": "max chat tokens over EVAL_FRAMINGS",
            "max_train_prompt_tokens": MAX_TRAIN_PROMPT_TOKENS,
        },
    }
    audit = out / "audit"
    write_json(audit / "counts.json", counts)
    write_json(audit / "licenses.json", LICENSES)
    write_json(audit / "leakage.json", leakage)
    write_json(audit / "near_duplicates.json", near)
    write_json(audit / "tokenizer.json", tokenizer_report)
    return {
        "train_written": len(clean),
        "train_loaded": loaded,
        "dropped": near["dropped"],
        "drop_uids": near["uids"],
        "by_reason": near["by_reason"],
        "leakage": leakage["overlaps"],
        "nli_train_skipped": leakage["nli_train_skipped"],
        "nli_val_skipped": leakage["nli_val_skipped"],
        "counts": counts,
        "tokenizer": tokenizer_report["bare_token_ids"],
        "seconds": round(time.perf_counter() - started, 3),
        "contamination_seconds": round(contamination_seconds, 3),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = build_dataset(args.items, args.raw, args.tokenizer, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
