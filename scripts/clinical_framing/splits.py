"""Zero-leakage clinical splits and context clipping for training prompts.

PMID and NCT intersections are counted and rejected. Train prompts are clipped
so the chat rendering stays within the token budget.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from scripts.clinical_framing.framing import Example, render, resolve_training_renders
from scripts.clinical_framing.tokenizer_audit import chat_prompt_token_ids, encode_text

HC_MAX_CONTEXT_TOKENS = 3072
MAX_TRAIN_PROMPT_TOKENS = 2048
MEDHALLU_SAMPLE_SIZE = 1000
PQA_TRAIN_RANK_LIMIT = 2500
OOD_DATASETS = ("healthcontradict", "pubmedqa", "nli4ct_p")
PQA_LABELS = ("YES", "NO", "ABSTAIN")
NLI_LABELS = ("ENTAILMENT", "CONTRADICTION")
HC_LABELS = ("YES", "NO")


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _decode(tokenizer: Any, token_ids: list[Any]) -> str:
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def clip_head_tail(
    text: str,
    max_tokens: int = HC_MAX_CONTEXT_TOKENS,
    tokenizer: Any | None = None,
) -> tuple[str, int, bool]:
    """Keep a head and a tail whose token budgets sum to max_tokens."""
    if tokenizer is not None:
        ids = encode_text(tokenizer, text)
        count = len(ids)
        if count <= max_tokens:
            return text, count, False
        head_n = max_tokens // 2
        tail_n = max_tokens - head_n
        head = _decode(tokenizer, ids[:head_n])
        tail = _decode(tokenizer, ids[-tail_n:] if tail_n else [])
        return f"{head}\n...\n{tail}", count, True
    words = text.split()
    count = len(words)
    if count <= max_tokens:
        return text, count, False
    head_n = max_tokens // 2
    tail_n = max_tokens - head_n
    return " ".join(words[:head_n]) + "\n...\n" + " ".join(words[-tail_n:]), count, True


def verify_split_leakage(
    pqa_art_pmids: set[int],
    pubmed_pmids: set[int],
    medhallu_all_pmids: set[int],
    medhallu_disjoint_pmids: set[int],
    nli_train_ncts: set[str],
    nli_val_ncts: set[str],
    nli_test_ncts: set[str],
) -> dict[str, Any]:
    """Return PMID and NCT overlap counts. Raise when any overlap is non-zero."""
    overlaps = {
        "pqa_artificial_pubmedqa": len(pqa_art_pmids & pubmed_pmids),
        "pqa_artificial_medhallu_all": len(pqa_art_pmids & medhallu_all_pmids),
        "medhallu_disjoint_pubmedqa": len(medhallu_disjoint_pmids & pubmed_pmids),
        "nli_train_test": len(nli_train_ncts & nli_test_ncts),
        "nli_val_test": len(nli_val_ncts & nli_test_ncts),
    }
    bad = {name: count for name, count in overlaps.items() if count}
    if bad:
        raise AssertionError(f"split leakage is non-zero: {bad}")
    return {
        "overlaps": overlaps,
        "sizes": {
            "pqa_artificial_pmids": len(pqa_art_pmids),
            "pubmedqa_pmids": len(pubmed_pmids),
            "medhallu_all_pmids": len(medhallu_all_pmids),
            "medhallu_disjoint_pmids": len(medhallu_disjoint_pmids),
            "nli_test_ncts": len(nli_test_ncts),
            "nli_train_ncts": len(nli_train_ncts),
            "nli_val_ncts": len(nli_val_ncts),
        },
    }


def _require_label(gold: str, label_space: tuple[str, ...], uid: str) -> None:
    if gold not in label_space:
        raise ValueError(f"gold {gold!r} is outside label space {label_space} for {uid}")


def _append_pqa(rows: list[dict[str, Any]], splits: dict[str, list[Example]]) -> set[int]:
    pmids: set[int] = set()
    for row in rows:
        rank = int(row["meta"]["sample_rank"])
        split = "train" if rank < PQA_TRAIN_RANK_LIMIT else "val"
        pubid = int(row["meta"]["pubid"])
        pmids.add(pubid)
        for cond in ("C", "C_ablated"):
            if cond not in row["contexts"]:
                continue
            uid = f"pqa_artificial:{row['item_id']}:{cond}"
            gold = row["gold"][cond]
            _require_label(gold, PQA_LABELS, uid)
            splits[split].append(
                Example(
                    uid=uid,
                    dataset="pqa_artificial",
                    split=split,
                    item_id=str(row["item_id"]),
                    cond=cond,
                    question=row["question"],
                    context=row["contexts"][cond],
                    label_space=PQA_LABELS,
                    gold=gold,
                    eligible=True,
                    cluster_id=f"pubid:{pubid}",
                    meta={"pubid": pubid, "sample_rank": rank},
                )
            )
    return pmids


def _append_pubmed(rows: list[dict[str, Any]], splits: dict[str, list[Example]]) -> set[int]:
    pmids: set[int] = set()
    for row in rows:
        pubid = int(row["meta"]["pubid"])
        pmids.add(pubid)
        for cond in ("C", "C_ablated"):
            if cond not in row["contexts"]:
                continue
            raw_gold = row["gold"][cond]
            eligible = raw_gold in PQA_LABELS
            uid = f"pubmedqa:{row['item_id']}:{cond}"
            gold = raw_gold if eligible else "YES"
            _require_label(gold, PQA_LABELS, uid)
            splits["test"].append(
                Example(
                    uid=uid,
                    dataset="pubmedqa",
                    split="test",
                    item_id=str(row["item_id"]),
                    cond=cond,
                    question=row["question"],
                    context=row["contexts"][cond],
                    label_space=PQA_LABELS,
                    gold=gold,
                    eligible=eligible,
                    cluster_id=f"pubid:{pubid}",
                    meta={"pubid": pubid, "raw_gold": raw_gold},
                )
            )
    return pmids


def _append_medhallu(rows: list[dict[str, Any]], splits: dict[str, list[Example]]) -> tuple[set[int], set[int]]:
    all_pmids = {int(row["meta"]["pubid"]) for row in rows}
    # Rows marked in_pqa_labeled share PMIDs with pubmedqa; the held-out pool is the complement.
    disjoint_rows = [row for row in rows if row["meta"].get("in_pqa_labeled") is False]
    disjoint_pmids = {int(row["meta"]["pubid"]) for row in disjoint_rows}
    ordered = sorted(disjoint_rows, key=lambda row: _stable_hash(f"medhallu_hard|{row['item_id']}"))
    for row in ordered[:MEDHALLU_SAMPLE_SIZE]:
        pubid = int(row["meta"]["pubid"])
        uid = f"medhallu_hard:{row['item_id']}:C"
        gold = row["gold"]["C"]
        _require_label(gold, PQA_LABELS, uid)
        splits["test"].append(
            Example(
                uid=uid,
                dataset="medhallu_hard",
                split="test",
                item_id=str(row["item_id"]),
                cond="C",
                question=row["question"],
                context=row["contexts"]["C"],
                label_space=PQA_LABELS,
                gold=gold,
                eligible=True,
                cluster_id=f"pubid:{pubid}",
                meta={"pubid": pubid, "difficulty": row["meta"].get("difficulty")},
            )
        )
    return all_pmids, disjoint_pmids


def _append_health(
    rows: list[dict[str, Any]],
    splits: dict[str, list[Example]],
    tokenizer: Any | None,
    max_context_tokens: int,
) -> None:
    for row in rows:
        question_id = int(row["meta"]["question_id"])
        clipped_pair: dict[str, tuple[str, int, bool]] = {}
        for cond in ("C_yes", "C_no"):
            clipped_pair[cond] = clip_head_tail(row["contexts"][cond], max_context_tokens, tokenizer)
        unclipped = (not clipped_pair["C_yes"][2]) and (not clipped_pair["C_no"][2])
        if tokenizer is None:
            unclipped = (
                unclipped and int(row["meta"]["C_yes_words"]) <= 3000 and int(row["meta"]["C_no_words"]) <= 3000
            )
        for cond, (text, full_length, clipped) in clipped_pair.items():
            uid = f"healthcontradict:{row['item_id']}:{cond}"
            gold = row["gold"][cond]
            _require_label(gold, HC_LABELS, uid)
            splits["test"].append(
                Example(
                    uid=uid,
                    dataset="healthcontradict",
                    split="test",
                    item_id=str(row["item_id"]),
                    cond=cond,
                    question=row["question"],
                    context=text,
                    label_space=HC_LABELS,
                    gold=gold,
                    eligible=True,
                    cluster_id=f"question_id:{question_id}",
                    meta={
                        "question_id": question_id,
                        "full_length": full_length,
                        "clipped": clipped,
                        "is_unclipped_pair": unclipped,
                    },
                )
            )


def _load_trial(ct_dir: Path, nct_id: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if nct_id not in cache:
        with (ct_dir / f"{nct_id}.json").open(encoding="utf-8") as handle:
            cache[nct_id] = json.load(handle)
    return cache[nct_id]


def _format_nli_premise(
    ct_dir: Path,
    primary_id: str,
    secondary_id: str | None,
    section_id: str,
    cache: dict[str, dict[str, Any]],
) -> str:
    primary = _load_trial(ct_dir, primary_id, cache).get(section_id, [])
    text = f"Primary trial \u2014 {section_id}:\n" + "\n".join(str(line) for line in primary)
    if secondary_id:
        secondary = _load_trial(ct_dir, secondary_id, cache).get(section_id, [])
        text += f"\n\nSecondary trial \u2014 {section_id}:\n" + "\n".join(str(line) for line in secondary)
    return text


def _append_nli_test(rows: list[dict[str, Any]], splits: dict[str, list[Example]]) -> set[str]:
    test_ncts: set[str] = set()
    for row in rows:
        meta = row["meta"]
        primary_id = str(meta["primary_id"]) if meta.get("primary_id") else None
        secondary_id = str(meta["secondary_id"]) if meta.get("secondary_id") else None
        if primary_id:
            test_ncts.add(primary_id)
        if secondary_id:
            test_ncts.add(secondary_id)
        orig_key = meta.get("orig_uuid") or meta.get("uuid")
        uid = f"nli4ct_p:{row['item_id']}:premise"
        gold = row["gold"]["premise"]
        _require_label(gold, NLI_LABELS, uid)
        splits["test"].append(
            Example(
                uid=uid,
                dataset="nli4ct_p",
                split="test",
                item_id=str(row["item_id"]),
                cond="premise",
                question=row["question"],
                context=row["contexts"]["premise"],
                label_space=NLI_LABELS,
                gold=gold,
                eligible=True,
                cluster_id=f"orig_uuid:{orig_key}",
                meta={
                    "uuid": meta.get("uuid"),
                    "orig_uuid": orig_key,
                    "is_original": bool(meta.get("is_original")),
                    "intervention": meta.get("intervention"),
                    "causal_type": meta.get("causal_type"),
                    "orig_label": meta.get("orig_label"),
                    "label_flipped": bool(meta.get("label_flipped")),
                    "primary_id": meta.get("primary_id"),
                    "secondary_id": meta.get("secondary_id"),
                },
            )
        )
    return test_ncts


def _append_nli_raw(
    raw_dir: Path,
    splits: dict[str, list[Example]],
    test_ncts: set[str],
) -> tuple[set[str], set[str], int, int]:
    nli_dir = raw_dir / "nli4ct_p" / "training_data"
    ct_dir = nli_dir / "CT json"
    cache: dict[str, dict[str, Any]] = {}
    train_ncts: set[str] = set()
    val_ncts: set[str] = set()
    skipped = {"train": 0, "val": 0}
    for raw_name, target_split, nct_set in (
        ("train.json", "train", train_ncts),
        ("dev.json", "val", val_ncts),
    ):
        with (nli_dir / raw_name).open(encoding="utf-8") as handle:
            raw_rows = json.load(handle)
        for uuid, entry in raw_rows.items():
            primary_id = str(entry["Primary_id"])
            secondary_id = str(entry["Secondary_id"]) if entry.get("Secondary_id") else None
            if primary_id in test_ncts or (secondary_id is not None and secondary_id in test_ncts):
                skipped[target_split] += 1
                continue
            nct_set.add(primary_id)
            if secondary_id is not None:
                nct_set.add(secondary_id)
            gold = str(entry["Label"]).upper()
            uid = f"nli4ct_p:{uuid}:premise"
            _require_label(gold, NLI_LABELS, uid)
            splits[target_split].append(
                Example(
                    uid=uid,
                    dataset="nli4ct_p",
                    split=target_split,
                    item_id=str(uuid),
                    cond="premise",
                    question=entry["Statement"],
                    context=_format_nli_premise(ct_dir, primary_id, secondary_id, entry["Section_id"], cache),
                    label_space=NLI_LABELS,
                    gold=gold,
                    eligible=True,
                    cluster_id=f"orig_uuid:{uuid}",
                    meta={
                        "uuid": uuid,
                        "orig_uuid": uuid,
                        "is_original": True,
                        "intervention": None,
                        "causal_type": None,
                        "primary_id": primary_id,
                        "secondary_id": secondary_id,
                    },
                )
            )
    return train_ncts, val_ncts, skipped["train"], skipped["val"]


def load_all_splits(
    items_dir: str | Path,
    raw_dir: str | Path,
    tokenizer: Any | None = None,
    max_context_tokens: int = HC_MAX_CONTEXT_TOKENS,
) -> tuple[dict[str, list[Example]], dict[str, Any]]:
    """Load train, val, and test examples. Raise when a kept PMID or NCT set overlaps."""
    items = Path(items_dir)
    raw = Path(raw_dir)
    splits: dict[str, list[Example]] = {"train": [], "val": [], "test": []}
    pqa_pmids = _append_pqa(_read_jsonl(items / "pqa_artificial.jsonl"), splits)
    test_ncts = _append_nli_test(_read_jsonl(items / "nli4ct_p.jsonl"), splits)
    train_ncts, val_ncts, train_skipped, val_skipped = _append_nli_raw(raw, splits, test_ncts)
    pubmed_pmids = _append_pubmed(_read_jsonl(items / "pubmedqa.jsonl"), splits)
    med_rows = _read_jsonl(items / "medhallu_hard.jsonl")
    med_all, med_disjoint = _append_medhallu(med_rows, splits)
    _append_health(_read_jsonl(items / "healthcontradict.jsonl"), splits, tokenizer, max_context_tokens)
    leakage = verify_split_leakage(pqa_pmids, pubmed_pmids, med_all, med_disjoint, train_ncts, val_ncts, test_ncts)
    leakage["nli_train_skipped"] = train_skipped
    leakage["nli_val_skipped"] = val_skipped
    return splits, leakage


def select_ood_framing_subset(
    test_examples: Sequence[Example],
    per_ds: int = 250,
    seed: int = 77,
) -> list[Example]:
    """Take a seeded eligible slice from healthcontradict, pubmedqa, and nli4ct_p."""
    rng = random.Random(seed)
    chosen: list[Example] = []
    for dataset in OOD_DATASETS:
        pool = [example for example in test_examples if example.eligible and example.dataset == dataset]
        rng.shuffle(pool)
        chosen.extend(pool[:per_ds])
    return chosen


def _prompt_tokens(example: Example, tokenizer: Any, renders: Sequence[tuple[str, int]]) -> int:
    longest = 0
    for framing, seed in renders:
        text = render(example, framing, seed).user_text
        longest = max(longest, len(chat_prompt_token_ids(tokenizer, text)))
    return longest


def _clip_token_ids(tokenizer: Any, token_ids: list[int], budget: int) -> str:
    head_n = budget // 2
    tail_n = budget - head_n
    head = _decode(tokenizer, token_ids[:head_n])
    tail = _decode(tokenizer, token_ids[-tail_n:] if tail_n else [])
    return f"{head}\n...\n{tail}"


def _fit_train_context(example: Example, tokenizer: Any, max_prompt_tokens: int) -> tuple[str, int]:
    renders = resolve_training_renders(example.uid)
    length = _prompt_tokens(example, tokenizer, renders)
    if length <= max_prompt_tokens:
        return example.context, length
    token_ids = encode_text(tokenizer, example.context)
    budget = max(1, len(token_ids) - (length - max_prompt_tokens) - 16)
    fitted = example.context
    fitted_length = length
    for _attempt in range(8):
        if token_ids and budget >= len(token_ids):
            budget = len(token_ids) - 1
        budget = max(budget, 1)
        fitted = _clip_token_ids(tokenizer, token_ids, budget) if token_ids else ""
        fitted_length = _prompt_tokens(replace(example, context=fitted), tokenizer, renders)
        if fitted_length <= max_prompt_tokens:
            return fitted, fitted_length
        budget -= fitted_length - max_prompt_tokens + 8
    raise ValueError(f"training prompt for {example.uid} is {fitted_length} tokens, above {max_prompt_tokens}")


def clip_training_contexts(
    examples: Sequence[Example],
    tokenizer: Any,
    max_prompt_tokens: int = MAX_TRAIN_PROMPT_TOKENS,
) -> tuple[list[Example], dict[str, int], int]:
    """Shorten train contexts until each training chat prompt fits in max_prompt_tokens.

    Returns the clipped examples, each uid's longest training prompt in tokens, and how many contexts changed.
    """
    clipped: list[Example] = []
    lengths: dict[str, int] = {}
    changed = 0
    for example in examples:
        context, length = _fit_train_context(example, tokenizer, max_prompt_tokens)
        if context != example.context:
            example = replace(example, context=context)
            changed += 1
        clipped.append(example)
        lengths[example.uid] = length
    return clipped, lengths, changed


def max_chat_prompt_tokens(
    examples: Sequence[Example],
    tokenizer: Any,
    framings: Sequence[str],
) -> dict[str, int]:
    """Longest chat-templated prompt per dataset, over framings."""
    maxima: dict[str, int] = {}
    for example in examples:
        length = 0
        for framing in framings:
            text = render(example, framing, 0).user_text
            length = max(length, len(chat_prompt_token_ids(tokenizer, text)))
        if length > maxima.get(example.dataset, 0):
            maxima[example.dataset] = length
    return maxima
