"""The pqa_artificial items: a seeded, class-balanced sample of machine-labelled PubMedQA rows whose evidence
ablation is ok, disjoint by pubid and normalized question from pqa_labeled and from every MedHallu row."""

from typing import Any

import numpy as np

from scripts.clinical_framing.sources.pubmed import (
    PQA_CONFIGS,
    ablate_context,
    build_pqa_item,
    join_medhallu,
    normalize_question,
)

DATASET = "pqa_artificial"
SEED = 20261130
N_PER_CLASS = 1500


def resolve_medhallu_pubids(pqa: dict[str, list[dict[str, Any]]], med: dict[str, list[dict[str, Any]]]) -> set[int]:
    """Every pubid a MedHallu row of any config joins to: the matched one, or every candidate of an ambiguous row."""
    pubids: set[int] = set()
    for config in PQA_CONFIGS:
        for join in join_medhallu(med[config], pqa[config]):
            indices = [join["pqa_index"]] if join["status"] == "matched" else join["candidates"]
            pubids.update(pqa[config][i]["pubid"] for i in indices)
    return pubids


def build_pqa_artificial_items(
    pqa: dict[str, list[dict[str, Any]]], med: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """``2 * N_PER_CLASS`` items (no first, yes filling the rest), each with its ``sample_rank`` in a seeded
    permutation."""
    artificial = pqa["pqa_artificial"]
    labeled_pubids = {r["pubid"] for r in pqa["pqa_labeled"]}
    excluded_pubids = labeled_pubids | resolve_medhallu_pubids(pqa, med)
    excluded_questions = {normalize_question(r["question"]) for r in pqa["pqa_labeled"]}
    excluded_questions |= {normalize_question(m["question"]) for config in PQA_CONFIGS for m in med[config]}
    excluded_questions |= {normalize_question(r["question"]) for r in artificial if r["pubid"] in excluded_pubids}

    candidates: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {"yes": [], "no": []}
    for row in sorted(artificial, key=lambda r: r["pubid"]):
        if (
            row["pubid"] in excluded_pubids
            or normalize_question(row["question"]) in excluded_questions
            or row["final_decision"] not in candidates
        ):
            continue
        ablation = ablate_context(row["contexts"], row["labels"])
        if ablation["ok"]:
            candidates[row["final_decision"]].append((row, ablation))

    rs = np.random.RandomState(SEED)
    n_no, n_yes = len(candidates["no"]), len(candidates["yes"])
    take_no = min(N_PER_CLASS, n_no)
    no_sel = sorted(rs.choice(n_no, take_no, replace=False).tolist())
    yes_sel = sorted(rs.choice(n_yes, 2 * N_PER_CLASS - take_no, replace=False).tolist())
    picked = [candidates["no"][i] for i in no_sel] + [candidates["yes"][i] for i in yes_sel]
    return [
        build_pqa_item(DATASET, *picked[k], {"sample_rank": rank})
        for rank, k in enumerate(rs.permutation(len(picked)).tolist())
    ]
