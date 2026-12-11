"""The medhallu_hard items: hard MedHallu questions joined to their PubMedQA abstract, gold the PubMedQA final
decision. The MedHallu hallucinated answer never enters an item."""

from typing import Any

from scripts.clinical_framing.sources.items import word_count
from scripts.clinical_framing.sources.pubmed import PQA_CONFIGS, join_medhallu, render_context

DATASET = "medhallu_hard"


def build_medhallu_hard_items(
    pqa: dict[str, list[dict[str, Any]]], med: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """One item per pubid over the matched hard rows of every config; the first in (config, row) order wins."""
    labeled_pubids = {r["pubid"] for r in pqa["pqa_labeled"]}
    items, seen = [], set()
    for config in PQA_CONFIGS:
        rows = pqa[config]
        for i, (m, join) in enumerate(zip(med[config], join_medhallu(med[config], rows), strict=True)):
            difficulty = m["difficulty"].strip().lower()
            if difficulty != "hard" or join["status"] != "matched":
                continue
            p = rows[join["pqa_index"]]
            if p["pubid"] in seen:
                continue
            seen.add(p["pubid"])
            c_text = render_context(p["contexts"], p["labels"])
            items.append(
                {
                    "dataset": DATASET,
                    "item_id": f"{DATASET}:{p['pubid']}",
                    "question": m["question"],
                    "label_space": ["YES", "NO"],
                    "contexts": {"C": c_text},
                    "gold": {"C": p["final_decision"].upper()},
                    "meta": {
                        "pubid": p["pubid"],
                        "medhallu_split": config,
                        "medhallu_row": i,
                        "difficulty": difficulty,
                        "hallucination_category": m["category"],
                        "final_decision": p["final_decision"],
                        "in_pqa_labeled": p["pubid"] in labeled_pubids,
                        "C_words": word_count(c_text),
                        "join_method": join["method"],
                        "knowledge_equal": join["knowledge_match"],
                    },
                }
            )
    return items
