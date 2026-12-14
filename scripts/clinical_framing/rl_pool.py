"""The wave-3 GRPO pool: labelled biomedical verification sources, decontaminated and balanced by source and class.

  python -m scripts.clinical_framing.rl_pool --sources-raw RAW --scifact-raw SCIFACT --nli-pool rl_pool.jsonl \
      --atlantic atlantic_med_pairs.jsonl --eval-dir EVAL --sft-pool pool.jsonl --out rl_pool_w3c.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from scripts.clinical_framing.contamination import drop_contaminated
from scripts.clinical_framing.framing import Example, load_examples, save_examples
from scripts.clinical_framing.source_balance import select_balanced
from scripts.clinical_framing.sources.items import stable_rank
from scripts.clinical_framing.sources.pqa_artificial import resolve_medhallu_pubids
from scripts.clinical_framing.sources.pubmed import (
    PQA_CONFIGS,
    ablate_context,
    join_medhallu,
    read_medhallu_rows,
    read_pqa_rows,
    render_context,
)

CLAIM_QUESTION = "Based on the context, is the following statement true?\nStatement: {claim}"
MEDHALLU_QUESTION = (
    "{question}\n\nProposed answer: {answer}\n\nIs the proposed answer correct according to the context?"
)
CLAIM_LABELS = ("YES", "NO", "ABSTAIN")
POLAR_LABELS = ("YES", "NO")
SCIFACT_GOLD = {"SUPPORT": "YES", "CONTRADICT": "NO"}
# Fresh pqa_artificial candidates drawn per final decision before balancing.
PQA_CANDIDATES_PER_CLASS = 900
POOL_SIZE = 3200
SEED = 20261212
_PUBID_CLUSTER = re.compile(r"^(?:pubid:)?(\d+)$")


def resolve_pubid(example: Example) -> int | None:
    """The PubMed id an example's context comes from, when it carries one."""
    if "pubid" in example.meta:
        return int(example.meta["pubid"])
    match = _PUBID_CLUSTER.match(example.cluster_id)
    return int(match.group(1)) if match and example.dataset != "nli4ct_p" else None


def build_scifact_examples(raw: Path) -> list[Example]:
    """One item per SciFact train (claim, abstract) pair: SUPPORT -> YES, CONTRADICT -> NO, and a claim with no
    evidence -> ABSTAIN on its first cited abstract."""
    corpus = {
        row["doc_id"]: f"{row['title'].strip()}\n{' '.join(s.strip() for s in row['abstract'])}"
        for row in pq.read_table(raw / "corpus" / "train" / "0000.parquet").to_pylist()
    }
    examples: dict[str, Example] = {}
    for row in pq.read_table(raw / "claims" / "train" / "0000.parquet").to_pylist():
        if row["evidence_label"]:
            doc_id, gold, cond = int(row["evidence_doc_id"]), SCIFACT_GOLD[row["evidence_label"]], "C"
        elif row["cited_doc_ids"]:
            doc_id, gold, cond = row["cited_doc_ids"][0], "ABSTAIN", "C_nei"
        else:
            continue
        uid = f"scifact:{row['id']}:{doc_id}:{cond}"
        examples.setdefault(
            uid,
            Example(
                uid=uid,
                dataset="scifact",
                split="train",
                item_id=f"{row['id']}:{doc_id}",
                cond=cond,
                question=CLAIM_QUESTION.format(claim=row["claim"].strip()),
                context=corpus[doc_id],
                label_space=CLAIM_LABELS,
                gold=gold,
                eligible=True,
                cluster_id=f"scifact_doc:{doc_id}",
                meta={"claim_id": row["id"], "doc_id": doc_id, "evidence_label": row["evidence_label"] or "NEI"},
            ),
        )
    return list(examples.values())


def build_medhallu_examples(raw: Path, excluded_pubids: set[int]) -> list[Example]:
    """MedHallu pqa_artificial rows of easy and medium difficulty matched to one PubMedQA abstract outside
    ``excluded_pubids``: the abstract, the question and either the ground-truth answer (YES) or the hallucinated one
    (NO), the side drawn from a hash of the row."""
    med = read_medhallu_rows(raw, "pqa_artificial")
    pqa = read_pqa_rows(raw, "pqa_artificial")
    examples = []
    for index, (row, join) in enumerate(zip(med, join_medhallu(med, pqa), strict=True)):
        if row["difficulty"].strip().lower() == "hard" or join["status"] != "matched":
            continue
        source = pqa[join["pqa_index"]]
        if source["pubid"] in excluded_pubids:
            continue
        truthful = stable_rank(f"medhallu:{index}") % 2 == 0
        answer = row["ground_truth"] if truthful else row["hallucinated_answer"]
        examples.append(
            Example(
                uid=f"medhallu:pqa_artificial:{index}:C",
                dataset="medhallu",
                split="train",
                item_id=f"pqa_artificial:{index}",
                cond="C",
                question=MEDHALLU_QUESTION.format(question=row["question"], answer=answer),
                context=render_context(source["contexts"], source["labels"]),
                label_space=POLAR_LABELS,
                gold="YES" if truthful else "NO",
                eligible=True,
                cluster_id=f"pubid:{source['pubid']}",
                meta={
                    "pubid": source["pubid"],
                    "difficulty": row["difficulty"],
                    "hallucination_category": row["category"],
                },
            )
        )
    return examples


def build_fresh_pqa_examples(raw: Path, excluded_pubids: set[int]) -> list[Example]:
    """Seeded pqa_artificial rows outside ``excluded_pubids``, pqa_labeled and every MedHallu-joined pubid, whose
    evidence ablation is ok: each gives ``C`` (gold its final decision) and ``C_ablated`` (gold ABSTAIN)."""
    pqa = {config: read_pqa_rows(raw, config) for config in PQA_CONFIGS}
    med = {config: read_medhallu_rows(raw, config) for config in PQA_CONFIGS}
    excluded = excluded_pubids | {r["pubid"] for r in pqa["pqa_labeled"]} | resolve_medhallu_pubids(pqa, med)
    picked: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {"yes": [], "no": []}
    for row in sorted(pqa["pqa_artificial"], key=lambda r: stable_rank(f"pqa_w3c:{r['pubid']}")):
        bucket = picked.get(row["final_decision"])
        if row["pubid"] in excluded or bucket is None or len(bucket) >= PQA_CANDIDATES_PER_CLASS:
            continue
        ablation = ablate_context(row["contexts"], row["labels"])
        if ablation["ok"]:
            bucket.append((row, ablation))
    examples = []
    for row, ablation in picked["yes"] + picked["no"]:
        contexts = {"C": render_context(row["contexts"], row["labels"]), "C_ablated": ablation["text"]}
        golds = {"C": row["final_decision"].upper(), "C_ablated": "ABSTAIN"}
        for cond, context in contexts.items():
            examples.append(
                Example(
                    uid=f"pqa_artificial:w3c:{row['pubid']}:{cond}",
                    dataset="pqa_artificial",
                    split="train",
                    item_id=f"w3c:{row['pubid']}",
                    cond=cond,
                    question=row["question"],
                    context=context,
                    label_space=CLAIM_LABELS,
                    gold=golds[cond],
                    eligible=True,
                    cluster_id=f"pubid:{row['pubid']}",
                    meta={"pubid": row["pubid"], "ablation_path": ablation["path"]},
                )
            )
    return examples


def _load_dir(directory: Path) -> list[Example]:
    return [example for path in sorted(directory.glob("*.jsonl")) for example in load_examples(path)]


def _dedupe(examples: Iterable[Example]) -> list[Example]:
    seen: set[tuple[str, str]] = set()
    kept = []
    for example in examples:
        key = (example.question.strip(), example.context.strip())
        if key not in seen:
            seen.add(key)
            kept.append(example)
    return kept


def _length_stats(values: Sequence[int]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": statistics.median(ordered),
        "p95": ordered[int(0.95 * (len(ordered) - 1))],
        "max": ordered[-1],
    }


def build_rl_pool(args: argparse.Namespace) -> dict[str, Any]:
    """Every candidate source, minus SFT-pool uids, clusters and pubids, eval pubids and every eval or SFT near
    duplicate, balanced by :func:`select_balanced`; writes the pool and its audit JSON."""
    eval_examples = _load_dir(Path(args.eval_dir))
    sft = load_examples(Path(args.sft_pool))
    previous_rl = load_examples(Path(args.nli_pool))
    held_pubids = {pubid for example in eval_examples + sft + previous_rl if (pubid := resolve_pubid(example))}
    raw = Path(args.sources_raw)
    nli = [example for example in previous_rl if example.dataset == "nli4ct_p"]
    candidates = (
        build_scifact_examples(Path(args.scifact_raw))
        + build_medhallu_examples(raw, held_pubids)
        + build_fresh_pqa_examples(raw, held_pubids)
        + nli
        + load_examples(Path(args.atlantic))
    )
    by_source = Counter(example.dataset for example in candidates)
    sft_uids = {example.uid for example in sft}
    sft_clusters = {example.cluster_id for example in sft}
    eval_pubids = {pubid for example in eval_examples + sft if (pubid := resolve_pubid(example))}
    excluded = Counter()
    kept = []
    for example in candidates:
        if example.uid in sft_uids:
            excluded["sft_uid"] += 1
        elif example.cluster_id in sft_clusters:
            excluded["sft_cluster"] += 1
        elif resolve_pubid(example) in eval_pubids:
            excluded["eval_or_sft_pubid"] += 1
        else:
            kept.append(example)
    kept, eval_report = drop_contaminated(kept, eval_examples)
    kept, sft_report = drop_contaminated(kept, sft)
    deduped = _dedupe(kept)
    excluded["duplicate_question_context"] = len(kept) - len(deduped)
    pool = select_balanced(deduped, args.size, args.seed)
    save_examples(Path(args.out), pool)
    table = Counter(f"{e.dataset}|{e.cond}|{e.gold}" for e in pool)
    sources = Counter(e.dataset for e in pool)
    audit = {
        "pool_size": len(pool),
        "seed": args.seed,
        "candidates_by_source": dict(sorted(by_source.items())),
        "eligible_after_decontamination": dict(sorted(Counter(e.dataset for e in deduped).items())),
        "source_x_cond_x_gold": dict(sorted(table.items())),
        "source_share": {source: round(count / len(pool), 4) for source, count in sorted(sources.items())},
        "gold_share": {gold: round(count / len(pool), 4) for gold, count in Counter(e.gold for e in pool).items()},
        "excluded": dict(excluded),
        "eval_contamination": {k: eval_report[k] for k in ("dropped", "by_reason", "eval_rows", "eval_rows_indexed")},
        "sft_contamination": {k: sft_report[k] for k in ("dropped", "by_reason", "eval_rows", "eval_rows_indexed")},
        "context_chars": {
            source: _length_stats([len(e.context) for e in pool if e.dataset == source]) for source in sorted(sources)
        },
        "question_chars": _length_stats([len(e.question) for e in pool]),
    }
    Path(args.out).with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sources-raw", required=True, help="raw dir holding pubmedqa/ and medhallu/ parquets")
    parser.add_argument("--scifact-raw", required=True, help="allenai/scifact parquet export (claims/, corpus/)")
    parser.add_argument("--nli-pool", required=True, help="the previous GRPO pool; its nli4ct_p items are reused")
    parser.add_argument("--atlantic", required=True, help="atlantic_med_pairs.jsonl")
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--sft-pool", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=POOL_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    print(json.dumps(build_rl_pool(parser.parse_args(argv)), indent=2))


if __name__ == "__main__":
    main()
