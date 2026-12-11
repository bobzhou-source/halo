"""The pubmedqa items: every expert-labelled PubMedQA row (``pqa_labeled``) with its full and evidence-ablated
contexts."""

from typing import Any

from scripts.clinical_framing.sources.pubmed import ablate_context, build_pqa_item

DATASET = "pubmedqa"


def build_pubmedqa_items(labeled_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [build_pqa_item(DATASET, row, ablate_context(row["contexts"], row["labels"])) for row in labeled_rows]
