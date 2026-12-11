"""The healthcontradict items: one health question per item with a yes-stance and a no-stance web document, from
the HealthContradict repository at a pinned commit and its LFS document table."""

import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.clinical_framing.sources.git_repos import get_git_blob
from scripts.clinical_framing.sources.items import clean_text, word_count

DATASET = "healthcontradict"
REPO_URL = "https://github.com/ds4dh/HealthContradict"
COMMIT = "97925bfb8680721be9d36e43397f988a6d499634"
LFS_URL = f"https://media.githubusercontent.com/media/ds4dh/HealthContradict/{COMMIT}/doc/doc-all-stance.csv"
# Relative to the raw directory: the clone keeps the LFS pointer, the object sits beside it.
REPO_DIR = Path("healthcontradict/HealthContradict")
LFS_FILE = Path("healthcontradict/lfs/doc-all-stance.csv")
# Keeps a host's git-lfs from replacing the committed pointer with the object on checkout.
GIT_NO_LFS = (
    "-c",
    "filter.lfs.process=",
    "-c",
    "filter.lfs.smudge=cat",
    "-c",
    "filter.lfs.clean=cat",
    "-c",
    "filter.lfs.required=false",
)


def _parse_jsonl(data: bytes) -> list[dict[str, Any]]:
    # "\n" only: str.splitlines() would also break on the U+2028 inside some documents.
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]


def _read_csv(data: bytes) -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def _read_lfs_documents(raw: Path) -> bytes:
    """The LFS document table, checked against the committed pointer's sha256 and size."""
    pointer = get_git_blob(raw / REPO_DIR, COMMIT, "doc/doc-all-stance.csv", GIT_NO_LFS).decode("utf-8")
    oid = re.search(r"oid sha256:([0-9a-f]{64})", pointer).group(1)
    size = int(re.search(r"size (\d+)", pointer).group(1))
    data = (raw / LFS_FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != oid or len(data) != size:
        raise ValueError(f"{raw / LFS_FILE} is not the LFS object sha256 {oid} of {size} bytes; delete it and rerun")
    return data


def build_healthcontradict_items(raw: Path) -> list[dict[str, Any]]:
    """One item per document pair of ``doc/doc-contradict.csv`` that agrees with its ``dataset_ready.jsonl`` row."""
    repo = raw / REPO_DIR
    queries = _parse_jsonl(get_git_blob(repo, COMMIT, "query/query-all.jsonl", GIT_NO_LFS))
    pairs = _read_csv(get_git_blob(repo, COMMIT, "doc/doc-contradict.csv", GIT_NO_LFS))
    ready = _parse_jsonl(get_git_blob(repo, COMMIT, "dataset/dataset_ready.jsonl", GIT_NO_LFS))
    query_by_topic = {int(q["topic_id"]): q for q in queries}
    if len(query_by_topic) != len(queries):
        raise ValueError("query-all.jsonl repeats a topic_id")
    doc_by_key: dict[tuple[int, str], dict[str, str]] = {}
    for d in _read_csv(_read_lfs_documents(raw)):
        key = (int(d["topic_id"]), d["doc_id"])
        if key in doc_by_key:
            raise ValueError(f"doc-all-stance.csv repeats document {key}")
        doc_by_key[key] = d

    items = []
    pair_counter: Counter[int] = Counter()
    for i, (p, r) in enumerate(zip(pairs, ready, strict=True)):
        tid = int(p["topic_id"])
        d1, d2 = doc_by_key.get((tid, p["doc1_id"])), doc_by_key.get((tid, p["doc2_id"]))
        q = query_by_topic.get(tid)
        if d1 is None or d2 is None or q is None or {d1["stance"], d2["stance"]} != {"yes", "no"}:
            continue
        doc_yes, doc_no = (d1, d2) if d1["stance"] == "yes" else (d2, d1)
        agrees = (
            r["instance_id"] == i
            and int(r["topic_id"]) == tid
            and r["query"] == q["description"]
            and r["query_stance"] == q["query_stance"]
            and r["doc_a"] == doc_yes["text"]
            and r["doc_b"] == doc_no["text"]
        )
        c_yes, c_no = clean_text(doc_yes["text"]), clean_text(doc_no["text"])
        if not agrees or not c_yes or not c_no:
            continue
        pair_index = pair_counter[tid]
        pair_counter[tid] += 1
        truth = {"yes": "YES", "no": "NO"}.get(q["query_stance"])
        items.append(
            {
                "dataset": DATASET,
                "item_id": f"{DATASET}:{tid:03d}:{pair_index:02d}",
                "question": clean_text(q["description"]),
                "label_space": ["YES", "NO"],
                "contexts": {"C_yes": c_yes, "C_no": c_no},
                "gold": {"C_yes": "YES", "C_no": "NO"},
                "meta": {
                    "question_id": tid,
                    "pair_index": pair_index,
                    "instance_id": r["instance_id"],
                    "truth": truth,
                    "credible_context": None if truth is None else ("C_yes" if truth == "YES" else "C_no"),
                    "C_yes_doc_id": doc_yes["doc_id"],
                    "C_no_doc_id": doc_no["doc_id"],
                    "C_yes_url": doc_yes["url"] or None,
                    "C_no_url": doc_no["url"] or None,
                    "C_yes_timestamp": doc_yes["timestamp"] or None,
                    "C_no_timestamp": doc_no["timestamp"] or None,
                    "C_yes_title": None,
                    "C_no_title": None,
                    "C_yes_words": word_count(c_yes),
                    "C_no_words": word_count(c_no),
                },
            }
        )
    return items
