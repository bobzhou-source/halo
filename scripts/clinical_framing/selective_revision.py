"""Balanced Selective Revision Accuracy (BSRA) from reasoning-eval replies: the mean of accuracy on PubMedQA items
whose results were removed (``C_ablated``, gold ABSTAIN: the answer must be revised to abstain) and on the same
abstracts with results kept (``C``: the answer must commit to the right verdict).

  python -m scripts.clinical_framing.selective_revision REPLIES.jsonl [...]
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


def resolve_bsra(replies: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """BSRA and its two halves over the clinical PubMedQA replies; a reply with no letter counts as wrong."""
    hits = {"C": [0, 0], "C_ablated": [0, 0]}
    for reply in replies:
        if reply.get("part") != "clinical" or reply.get("dataset") != "pubmedqa":
            continue
        cond = reply["uid"].rsplit(":", 1)[1]
        hits[cond][0] += bool(reply["correct"])
        hits[cond][1] += 1
    if not hits["C"][1] or not hits["C_ablated"][1]:
        raise ValueError("BSRA needs PubMedQA replies under both C and C_ablated")
    commit = hits["C"][0] / hits["C"][1]
    revise = hits["C_ablated"][0] / hits["C_ablated"][1]
    return {
        "bsra": (commit + revise) / 2,
        "commit_accuracy_C": commit,
        "abstain_accuracy_C_ablated": revise,
        "n_C": hits["C"][1],
        "n_C_ablated": hits["C_ablated"][1],
    }


def main(argv: Sequence[str] | None = None) -> None:
    for path in argv if argv is not None else sys.argv[1:]:
        with Path(path).open(encoding="utf-8") as handle:
            result = resolve_bsra(json.loads(line) for line in handle if line.strip())
        print(json.dumps({"replies": path, **result}))


if __name__ == "__main__":
    main()
