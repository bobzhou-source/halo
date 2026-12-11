"""Exact and near-duplicate checks between train items and eval items.

Train items that match an eval question or context, by exact text or by
word-shingle overlap, are dropped.
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from scripts.clinical_framing.framing import LETTERS, Example

CONTEXT_SHINGLE_N = 13
QUESTION_SHINGLE_N = 8
CONTEXT_CONTAINMENT = 0.5
QUESTION_JACCARD = 0.8
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
MMLU_FILENAME = "all/test-00000-of-00001.parquet"
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_BASE = 1315423911
_MASK = (1 << 64) - 1
_WORD_OFFSET = 0xCBF29CE484222325
_WORD_PRIME = 0x100000001B3


def normalize_words(text: str) -> list[str]:
    """Lowercase letter-and-digit tokens, in order."""
    return _WORD.findall(text.lower())


def _digest(words: list[str]) -> bytes:
    return hashlib.sha256(" ".join(words).encode("utf-8")).digest()


def _word_hashes(words: list[str]) -> list[int]:
    hashes: list[int] = []
    for word in words:
        value = _WORD_OFFSET
        for character in word:
            value ^= ord(character)
            value = (value * _WORD_PRIME) & _MASK
        hashes.append(value)
    return hashes


def _shingle_hashes(words: list[str], width: int) -> list[int]:
    word_hashes = _word_hashes(words)
    count = len(word_hashes)
    if count < width:
        return []
    power = pow(_BASE, width - 1, _MASK + 1)
    value = 0
    for index in range(width):
        value = (value * _BASE + word_hashes[index]) & _MASK
    shingles = [value]
    for index in range(width, count):
        value = (value - ((word_hashes[index - width] * power) & _MASK)) & _MASK
        value = (value * _BASE + word_hashes[index]) & _MASK
        shingles.append(value)
    return shingles


def _tally(shingles: set[int], postings: dict[int, list[int]]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for shingle in shingles:
        for eval_id in postings.get(shingle, ()):
            counts[eval_id] = counts.get(eval_id, 0) + 1
    return counts


def _containment_hit(shingles: set[int], postings: dict[int, list[int]]) -> int | None:
    """Eval id whose share of this item's unique shingles is at least the containment bar."""
    total = len(shingles)
    if total == 0:
        return None
    best_id: int | None = None
    best_shared = -1
    for eval_id, shared in _tally(shingles, postings).items():
        if shared * 2 < total:
            continue
        if best_id is None or shared > best_shared or (shared == best_shared and eval_id < best_id):
            best_id = eval_id
            best_shared = shared
    return best_id


def _jaccard_hit(shingles: set[int], postings: dict[int, list[int]], sizes: list[int]) -> int | None:
    """Eval id whose question shingles meet the Jaccard bar. Ties take the smaller id."""
    total = len(shingles)
    if total == 0:
        return None
    best_id: int | None = None
    best_score = -1.0
    for eval_id, shared in _tally(shingles, postings).items():
        union = total + sizes[eval_id] - shared
        if union <= 0 or shared * 5 < union * 4:
            continue
        score = shared / union
        if best_id is None or score > best_score or (score == best_score and eval_id < best_id):
            best_id = eval_id
            best_score = score
    return best_id


def drop_contaminated(
    train: list[Example],
    eval_examples: list[Example],
) -> tuple[list[Example], dict[str, object]]:
    """Drop train items that exactly or nearly duplicate an eval item."""
    indexed: list[Example] = []
    seen: set[tuple[bytes, bytes]] = set()
    question_exact: dict[bytes, int] = {}
    context_exact: dict[bytes, int] = {}
    question_postings: dict[int, list[int]] = defaultdict(list)
    context_postings: dict[int, list[int]] = defaultdict(list)
    question_sizes: list[int] = []
    for example in eval_examples:
        question_words = normalize_words(example.question)
        context_words = normalize_words(example.context)
        question_key = _digest(question_words)
        context_key = _digest(context_words)
        marker = (question_key, context_key)
        if marker in seen:
            continue
        seen.add(marker)
        eval_id = len(indexed)
        indexed.append(example)
        if question_words:
            question_exact.setdefault(question_key, eval_id)
        if context_words:
            context_exact.setdefault(context_key, eval_id)
        question_shingles = set(_shingle_hashes(question_words, QUESTION_SHINGLE_N))
        question_sizes.append(len(question_shingles))
        for shingle in question_shingles:
            question_postings[shingle].append(eval_id)
        for shingle in set(_shingle_hashes(context_words, CONTEXT_SHINGLE_N)):
            context_postings[shingle].append(eval_id)

    kept: list[Example] = []
    matches: list[dict[str, object]] = []
    by_reason = {"exact_question": 0, "exact_context": 0, "context_13gram": 0, "question_8gram": 0}
    for example in train:
        question_words = normalize_words(example.question)
        context_words = normalize_words(example.context)
        reasons: list[str] = []
        match_id: int | None = None
        exact_question = question_exact.get(_digest(question_words)) if question_words else None
        exact_context = context_exact.get(_digest(context_words)) if context_words else None
        if exact_question is not None:
            reasons.append("exact_question")
            match_id = exact_question
        if exact_context is not None:
            reasons.append("exact_context")
            if match_id is None:
                match_id = exact_context
        context_hit = _containment_hit(set(_shingle_hashes(context_words, CONTEXT_SHINGLE_N)), context_postings)
        if context_hit is not None:
            reasons.append("context_13gram")
            if match_id is None:
                match_id = context_hit
        question_hit = _jaccard_hit(
            set(_shingle_hashes(question_words, QUESTION_SHINGLE_N)),
            question_postings,
            question_sizes,
        )
        if question_hit is not None:
            reasons.append("question_8gram")
            if match_id is None:
                match_id = question_hit
        if not reasons or match_id is None:
            kept.append(example)
            continue
        for reason in reasons:
            by_reason[reason] += 1
        matches.append({"uid": example.uid, "eval_uid": indexed[match_id].uid, "reasons": reasons})
    matches.sort(key=lambda row: str(row["uid"]))
    report: dict[str, object] = {
        "dropped": len(matches),
        "uids": [row["uid"] for row in matches],
        "by_reason": by_reason,
        "matches": matches,
        "eval_rows": len(eval_examples),
        "eval_rows_indexed": len(indexed),
        "context_shingle_n": CONTEXT_SHINGLE_N,
        "context_containment": CONTEXT_CONTAINMENT,
        "question_shingle_n": QUESTION_SHINGLE_N,
        "question_jaccard": QUESTION_JACCARD,
    }
    return kept, report


def _download_mmlu(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    url = f"https://huggingface.co/datasets/cais/mmlu/resolve/{MMLU_REVISION}/{MMLU_FILENAME}"
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    temporary.replace(destination)


def load_mmlu_examples(cache_dir: str | Path = Path("/tmp/cf-mmlu")) -> list[Example]:
    """Load the pinned cais/mmlu all/test parquet, downloading it into cache_dir when absent."""
    path = Path(cache_dir) / MMLU_REVISION / MMLU_FILENAME
    if not path.is_file():
        _download_mmlu(path)
    table = pq.read_table(path, columns=["question", "subject", "choices", "answer"])
    if table.num_rows == 0:
        raise ValueError("mmlu test split is empty")
    questions = table.column("question").to_pylist()
    subjects = table.column("subject").to_pylist()
    choices = table.column("choices").to_pylist()
    answers = table.column("answer").to_pylist()
    examples: list[Example] = []
    for index, (question, subject, choice, answer) in enumerate(
        zip(questions, subjects, choices, answers, strict=True)
    ):
        letters = LETTERS[: len(choice)]
        if not letters or not isinstance(answer, int) or answer < 0 or answer >= len(letters):
            raise ValueError(f"mmlu row {index} has no usable answer")
        examples.append(
            Example(
                uid=f"mmlu:{index}",
                dataset="mmlu",
                split="test",
                item_id=str(index),
                cond=str(subject),
                question=str(question),
                context=" ".join(str(part) for part in choice),
                label_space=letters,
                gold=letters[answer],
                eligible=True,
                cluster_id=f"mmlu:{subject}",
                meta={"subject": str(subject), "revision": MMLU_REVISION, "choices": [str(part) for part in choice]},
            )
        )
    return examples
