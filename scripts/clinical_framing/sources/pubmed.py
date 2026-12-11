"""PubMedQA and MedHallu at pinned revisions: parquet rows, context rendering, evidence ablation, the
MedHallu-to-PubMedQA join and the PubMedQA-shaped item."""

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from scripts.clinical_framing.sources.items import clean_text, word_count

PUBMEDQA_REPO = "qiaojin/PubMedQA"
PUBMEDQA_REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
MEDHALLU_REPO = "UTAustin-AIHealth/MedHallu"
MEDHALLU_REVISION = "515060458a945c633debc6fd5baac7764416b724"
PQA_CONFIGS = ("pqa_labeled", "pqa_artificial")
PARQUET_NAME = "train-00000-of-00001.parquet"
# (raw sub-directory, Hub dataset repo, revision): each holds <config>/PARQUET_NAME for every PQA_CONFIGS entry.
HF_SOURCES = (("pubmedqa", PUBMEDQA_REPO, PUBMEDQA_REVISION), ("medhallu", MEDHALLU_REPO, MEDHALLU_REVISION))

# Placeholder labels the PubMed XML parser emits for sections without a real heading.
PLACEHOLDER_LABELS = frozenset({"", "UNLABELLED", "UNLABELED", "UNASSIGNED", "NONE", "NAN"})
# A section is result-like when its uppercased label contains any of these.
RESULT_KEYWORDS = (
    "RESULT",
    "FINDING",
    "CONCLUSION",
    "INTERPRETATION",
    "DISCUSSION",
    "SUMMARY",
    "OBSERVATION",
    "SYNTHESIS",  # DATA SYNTHESIS: the pooled results of a systematic review
    "LIMITATION",  # discusses results already reported
    "CASE REPORT",  # a case narrative is the evidence
    "CASE PRESENTATION",
    "CASE DESCRIPTION",
    "MAIN BODY",
)
# Result-like only as the whole label: too generic as substrings.
RESULT_EXACT_LABELS = frozenset({"PRESENTATION", "DESCRIPTION", "OUTCOME OF THE CASE"})
# Labels that match a keyword above but describe background: never result-like.
NON_RESULT_LABEL_PATTERNS = (re.compile(r"SUMMARY (OF )?BACKGROUND"),)
ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "et al.",
    "vs.",
    "approx.",
    "ca.",
    "cf.",
    "Fig.",
    "fig.",
    "No.",
    "no.",
    "Dr.",
    "St.",
    "Inc.",
    "Ltd.",
    "Co.",
    "Jr.",
    "Sr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Prof.",
    "resp.",
)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
# The fallback ablation keeps sentences before the first one matching any of these.
RESULTS_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("p_value", re.compile(r"\bp\s*(?:value\s*)?[<>=≤≥]\s*0?[.·]\d|\bp\s*-?\s*values?\b|\bp\s*[<>=≤≥]\s*\.\d", re.I)),
    (
        "ci_or_effect",
        re.compile(
            r"\b\d+\s?%\s*(?:CI|confidence interval)|\bconfidence intervals?\b|\b(?:odds|hazard|risk|rate) ratios?\b"
            r"|\b(?:OR|HR|RR|aOR|AOR|IRR)\s*[=:,]?\s*\d",
            re.I,
        ),
    ),
    ("significance", re.compile(r"\b(?:statistically\s+)?(?:non-?)?significan(?:t|tly|ce)\b", re.I)),
    (
        "we_found",
        re.compile(
            r"\bwe\s+(?:also\s+)?(?:found|find|observed|observe|showed|show|demonstrated|demonstrate|identified|noted"
            r"|detected|confirmed|report(?:ed)?)\b",
            re.I,
        ),
    ),
    (
        "results_showed",
        re.compile(
            r"\b(?:results?|findings|data|analys[ie]s|outcomes?)\s+(?:also\s+)?(?:showed|show|shows|demonstrated"
            r"|demonstrate|demonstrates|revealed|reveal|reveals|indicated|indicate|indicates|suggested|suggest|suggests"
            r"|confirmed|confirm|confirms)\b",
            re.I,
        ),
    ),
    (
        "was_comparative",
        re.compile(
            r"\b(?:was|were|is|are|had|has|have)\s+(?:not\s+)?(?:(?:significantly|statistically significantly|markedly"
            r"|slightly|substantially|strongly|independently|positively|negatively|inversely|also)\s+)?"
            r"(?:higher|lower|greater|smaller|larger|shorter|longer|increased|decreased|reduced|elevated|improved"
            r"|worse|better|associated|correlated|related|predictive|similar|comparable|superior|inferior)\b",
            re.I,
        ),
    ),
    ("conclude", re.compile(r"\bconclu(?:de|ded|des|sion|sions)\b|\bin summary\b|\btaken together\b", re.I)),
    ("these_results", re.compile(r"\b(?:these|our|the present)\s+(?:results|findings|data)\b", re.I)),
)
PERCENT = re.compile(r"\d+(?:[.·]\d+)?\s?%")
COMPARISON = re.compile(
    r"\b(?:vs\.?|versus|compared|comparison|than|increase[ds]?|decrease[ds]?|reduction|reduced|higher|lower|rose"
    r"|fell|difference|differed)\b",
    re.I,
)
MIN_ABLATED_WORDS = 20
MAX_FALLBACK_FRACTION = 0.5


def normalize_question(text: str) -> str:
    """Whitespace- and case-normalized question text, the key of fallback joins and exclusion matching."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _real_label(labels: Sequence[str] | None, i: int) -> str | None:
    if labels is None or i >= len(labels) or labels[i] is None:
        return None
    label = clean_text(labels[i])
    return None if label.upper() in PLACEHOLDER_LABELS else label


def render_context(contexts: Sequence[str], labels: Sequence[str] | None) -> str:
    """Non-empty sections joined by newlines, each prefixed ``"<LABEL>: "`` when it has a real parallel label."""
    parts = []
    for i, section in enumerate(contexts):
        text = clean_text(section)
        if not text:
            continue
        label = _real_label(labels, i)
        parts.append(f"{label}: {text}" if label else text)
    return "\n".join(parts)


def is_result_label(label: str | None) -> bool:
    if not label:
        return False
    upper = label.upper()
    if any(pattern.search(upper) for pattern in NON_RESULT_LABEL_PATTERNS):
        return False
    return upper.strip() in RESULT_EXACT_LABELS or any(keyword in upper for keyword in RESULT_KEYWORDS)


def split_sentences(text: str) -> list[str]:
    """Regex sentence split that does not break after ``ABBREVIATIONS`` or a single capital initial."""
    text = clean_text(text)
    if not text:
        return []
    out: list[str] = []
    for piece in SENTENCE_BOUNDARY.split(text):
        if out and (out[-1].endswith(ABBREVIATIONS) or re.search(r"\b[A-Z]\.$", out[-1])):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return [s.strip() for s in out if s.strip()]


def results_cues(sentence: str) -> list[str]:
    """Names of the results cues that fire on ``sentence``; empty for a background- or methods-like sentence."""
    hits = [name for name, pattern in RESULTS_CUE_PATTERNS if pattern.search(sentence)]
    if PERCENT.search(sentence) and COMPARISON.search(sentence):
        hits.append("percent_comparison")
    return hits


def ablate_context(contexts: Sequence[str], labels: Sequence[str] | None) -> dict[str, Any]:
    """The context with its results and conclusion evidence removed: ``text``, ``ok`` (at least
    ``MIN_ABLATED_WORDS`` kept), ``path``, ``dropped_labels``, ``kept_labels`` and ``kept_words``.

    Label path, when a section is result-like: keep the real-labelled sections before the first one. Fallback path:
    keep the sentences before the first results cue, at most ``MAX_FALLBACK_FRACTION`` of all sentences.
    """
    contexts = [clean_text(c) for c in contexts]
    real = [_real_label(labels, i) for i in range(len(contexts))]
    raw = [
        clean_text(labels[i]) if labels is not None and i < len(labels) and labels[i] is not None else ""
        for i in range(len(contexts))
    ]
    first_result = next((i for i, label in enumerate(real) if is_result_label(label)), None)
    if first_result is not None:
        path = "label"
        keep_idx = [i for i in range(first_result) if contexts[i] and real[i]]
        kept_sections = [(contexts[i], real[i]) for i in keep_idx]
        dropped_idx = [i for i in range(len(contexts)) if i not in keep_idx]
    else:
        path = "fallback"
        sentences = [(i, s) for i, c in enumerate(contexts) for s in split_sentences(c)]
        cue_at = next((k for k, (_, s) in enumerate(sentences) if results_cues(s)), len(sentences))
        by_section: dict[int, list[str]] = defaultdict(list)
        for i, s in sentences[: min(cue_at, int(len(sentences) * MAX_FALLBACK_FRACTION))]:
            by_section[i].append(s)
        keep_idx = sorted(by_section)
        kept_sections = [(" ".join(by_section[i]), real[i]) for i in keep_idx]
        dropped_idx = [i for i in range(len(contexts)) if i not in by_section]
    text = render_context([t for t, _ in kept_sections], [label or "" for _, label in kept_sections])
    kept_words = word_count(text)
    return {
        "text": text,
        "ok": kept_words >= MIN_ABLATED_WORDS,
        "path": path,
        "dropped_labels": [raw[i] for i in dropped_idx],
        "kept_labels": [raw[i] for i in keep_idx],
        "kept_words": kept_words,
    }


def build_pqa_row(row: dict[str, Any]) -> dict[str, Any]:
    """One PubMedQA parquet row with cleaned text and its context sections and labels as lists of str."""
    context = row["context"]
    labels = context.get("labels")
    return {
        "pubid": int(row["pubid"]),
        "question": clean_text(row["question"]),
        "contexts": [str(c) for c in context["contexts"]],
        "labels": None if labels is None else [str(x) for x in labels],
        "long_answer": clean_text(row["long_answer"]),
        "final_decision": str(row["final_decision"]).strip().lower(),
    }


def build_medhallu_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "question": clean_text(row["Question"]),
        "knowledge": [str(k) for k in row["Knowledge"]],
        "ground_truth": clean_text(row["Ground Truth"]),
        "difficulty": str(row["Difficulty Level"]),
        "hallucinated_answer": clean_text(row["Hallucinated Answer"]),
        "category": str(row["Category of Hallucination"]),
    }


def read_pqa_rows(raw: Path, config: str) -> list[dict[str, Any]]:
    return [build_pqa_row(r) for r in pq.read_table(raw / "pubmedqa" / config / PARQUET_NAME).to_pylist()]


def read_medhallu_rows(raw: Path, config: str) -> list[dict[str, Any]]:
    return [build_medhallu_row(r) for r in pq.read_table(raw / "medhallu" / config / PARQUET_NAME).to_pylist()]


def build_pqa_item(
    dataset: str, row: dict[str, Any], ablation: dict[str, Any], extra_meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    """PubMedQA-shaped item: condition ``C`` gold the final decision, plus ``C_ablated`` gold ``ABSTAIN`` when the
    ablation is ok."""
    c_text = render_context(row["contexts"], row["labels"])
    contexts = {"C": c_text}
    gold = {"C": row["final_decision"].upper()}
    if ablation["ok"]:
        contexts["C_ablated"] = ablation["text"]
        gold["C_ablated"] = "ABSTAIN"
    meta = {
        "pubid": row["pubid"],
        "final_decision": row["final_decision"],
        "section_labels": list(row["labels"] or []),
        "ablation": {k: ablation[k] for k in ("ok", "path", "dropped_labels", "kept_labels", "kept_words")},
        "C_words": word_count(c_text),
        "long_answer": row["long_answer"],
        **(extra_meta or {}),
    }
    return {
        "dataset": dataset,
        "item_id": f"{dataset}:{row['pubid']}",
        "question": row["question"],
        "label_space": ["YES", "NO"],
        "contexts": contexts,
        "gold": gold,
        "meta": meta,
    }


def join_medhallu(med_rows: Sequence[dict[str, Any]], pqa_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One join record per MedHallu row against the PubMedQA rows of the same config.

    Candidates come from the exact question, else the normalized one. One candidate pubid is ``matched`` (its
    knowledge-equal row first); several are ``matched`` only when the rows whose contexts equal the MedHallu
    knowledge share one pubid (``disambiguated_by_knowledge``), else ``ambiguous``; none is ``unmatched``.
    """
    exact: dict[str, list[int]] = defaultdict(list)
    normalized: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(pqa_rows):
        exact[r["question"]].append(i)
        normalized[normalize_question(r["question"])].append(i)
    out = []
    for m in med_rows:
        question = clean_text(m["question"])
        method = "exact"
        candidates = exact.get(question)
        if not candidates:
            method, candidates = "normalized", normalized.get(normalize_question(question), [])
        record: dict[str, Any] = {
            "method": method if candidates else None,
            "n_candidates": len(candidates),
            "candidates": list(candidates),
        }
        if not candidates:
            record.update(status="unmatched", pqa_index=None, knowledge_match=False)
            out.append(record)
            continue
        knowledge = [clean_text(k) for k in m["knowledge"]]
        kmatch = [i for i in candidates if [clean_text(c) for c in pqa_rows[i]["contexts"]] == knowledge]
        if len({pqa_rows[i]["pubid"] for i in candidates}) == 1:
            record.update(status="matched", pqa_index=(kmatch or candidates)[0], knowledge_match=bool(kmatch))
        elif len({pqa_rows[i]["pubid"] for i in kmatch}) == 1:
            record.update(status="matched", pqa_index=kmatch[0], knowledge_match=True, disambiguated_by_knowledge=True)
        else:
            record.update(status="ambiguous", pqa_index=None, knowledge_match=False)
        out.append(record)
    return out
