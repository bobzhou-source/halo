"""Atlantic-CC clinical pages and the counterfactual verification items built from them.

``harvest`` keeps the rows of locally downloaded Atlantic-CC parquet shards whose URL is on a clinical domain; ``docs``
cuts each page's abstract into labelled sections; ``pairs`` turns one quantitative results sentence per abstract into a
YES (meaning-preserving rewrite), NO (direction flip or quantity swap) or ABSTAIN (results ablated) claim item.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.clinical_framing.framing import Example, save_examples
from scripts.clinical_framing.sources.items import stable_rank
from scripts.clinical_framing.sources.pubmed import (
    ablate_context,
    is_result_label,
    render_context,
    results_cues,
    split_sentences,
)

ALLOWED_DOMAINS = (
    "clinicaltrials.gov",
    "pmc.ncbi.nlm.nih.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "fda.gov",
    "cochranelibrary.com",
    "bmj.com",
    "nejm.org",
    "jamanetwork.com",
    "cdc.gov",
    "who.int",
)
# PMC and PubMed pages also live under their legacy www.ncbi.nlm.nih.gov paths.
ALLOWED_URL = re.compile(
    r"^https?://(?:(?:[a-z0-9-]+\.)*(?:"
    + "|".join(re.escape(domain) for domain in ALLOWED_DOMAINS)
    + r")(?::\d+)?/|www\.ncbi\.nlm\.nih\.gov/(?:pmc|pubmed)/)",
    re.I,
)
HARVEST_COLUMNS = ("record_id", "url", "crawl", "text", "fasttext_score", "pooled_prob", "modernbert_prob")
MIN_PAGE_CHARS = 600
# A page qualifies when its best Atlantic-CC quality score reaches this and its abstract renders inside the window.
MIN_QUALITY = 0.5
CONTEXT_CHARS = (600, 4500)
MIN_ASCII_SHARE = 0.97
TARGET_CHARS = (50, 400)
MIN_ABLATED_CHARS = 250
DATASET = "atlantic_med_cf"
CLAIM_QUESTION = "Based on the context, is the following statement true?\nStatement: {claim}"
CLAIM_LABELS = ("YES", "NO", "ABSTAIN")

ABSTRACT_HEADING = re.compile(r"^(#+)\s*abstract\s*$", re.I)
HEADING = re.compile(r"^(#+)\s*(.+?)\s*:?\s*$")
BOLD_LABEL = re.compile(r"^\*\*([^*]{2,60}?):?\*\*:?\s*")
# Headings and bold labels that continue an abstract; any other heading ends it.
ABSTRACT_PART = re.compile(
    r"^(?:background|objectives?|aims?|purpose|context|importance|rationale|methods?|methodology|materials|design"
    r"|setting|participants|patients|subjects|interventions?|measurements|main outcome|outcomes?|exposures?"
    r"|results?|findings|conclusions?|interpretation|significance|study|approach|data|main results|authors)",
    re.I,
)
ABSTRACT_END = re.compile(r"^(?:\**\s*)?(?:keywords?|key words|trial registration|copyright|©|pmid|doi\b)", re.I)
NUMBER = re.compile(r"\d+(?:[.·]\d+)?")
P_VALUE = re.compile(r"\bp\s*(?:value\s*)?([<>=≤≥])\s*(0?[.·]\d+)", re.I)
INLINE_P = re.compile(r"\s*[,;]\s*(?:with\s+)?p\s*(?:value\s*)?[<>=≤≥]\s*0?[.·]\d+", re.I)
INLINE_CI = re.compile(
    r"\s*[,;]\s*(?:\d+\s?%\s*)?(?:CI|confidence interval)\s*[:=,]?\s*-?[\d.·]+\s*%?\s*(?:[-–,]|to)\s*-?[\d.·]+\s*%?",
    re.I,
)
STAT_PAREN = re.compile(
    r"\s*[(\[][^()\[\]]*?(?:\bp\s*(?:value\s*)?[<>=≤≥]|\bCI\b|confidence interval|±|\bSD\b|\bIQR\b|\bSEM?\b"
    r"|\b(?:a?OR|HR|RR|IRR)\s*[=:,]?\s*\d)[^()\[\]]*[)\]]",
    re.I,
)
LEADING_DISCOURSE = re.compile(
    r"^(?:(?:in addition|additionally|however|overall|moreover|furthermore|notably|importantly|similarly|likewise"
    r"|specifically|interestingly|finally|in total|in summary|thus|therefore|in this study|in our study),"
    r"|(?:results?|findings):)\s+",
    re.I,
)
LEADING_REPORT = re.compile(
    r"^(?:we|the authors|this study|our study|our results|the results|results|our data|the data|our analysis"
    r"|the analysis|this analysis|the study)\s+(?:also\s+)?(?:found|showed|show|shows|demonstrated|demonstrate"
    r"|revealed|reveal|indicated|observed|noted|confirmed)\s+that\s+",
    re.I,
)
# A target sentence asserts a plain result: no negation, hedge, contrast, approximation or interval.
UNSUITABLE = re.compile(
    r"\b(?:not|no|nor|neither|without|never|none|fail(?:ed|s)?|unchanged|unaffected|similar(?:ly)?|comparable"
    r"|equivalent|non-?significant(?:ly)?|insignificant|independent(?:ly)?|regardless|unlike|except|only|despite"
    r"|although|whereas|while|but|may|might|could|can|cannot|would|should|whether|if|suggest\w*|hypothes\w*|aim\w*"
    r"|objective|purpose|expected|predicted|potential(?:ly)?|possibl\w*|likely|unlikely|appear\w*|seem\w*|trend\w*"
    r"|tended|approximately|about|around|nearly|almost|up to|at least|at most|more than|less than|over|under"
    r"|between|range[ds]?|ranging|from|IQR|interquartile|CI|confidence|SD|SEM?|NS|table|figure|fig)\b|n't\b|±|\+/-|non-",
    re.I,
)
# Statistics the stripping would leave half-removed: an unlabelled dispersion ("mean (SD) age was 43 (15)",
# "9.1 months (4.2-18.0)"), nested brackets, or a p-value in scientific notation.
BARE_DISPERSION = re.compile(
    r"\((?:SD|SEM?|IQR|range|%)\)|\(\s*[\d.·]+\s*[-–]\s*[\d.·]+\s*\)|\([^()]*\[|\[[^\[\]]*\(|×\s*10", re.I
)
# A page is clinical when its abstract names at least two of these.
CLINICAL_TERMS = re.compile(
    r"\b(?:patients?|clinical|disease|treat(?:ed|ment)|therap(?:y|ies|eutic)|trial|mortality|hospital\w*|cohort"
    r"|participants|diagnos\w+|dose|surg\w+|symptoms?|infection|cancer|randomi[sz]ed|placebo|morbidity|adverse)\b",
    re.I,
)
MIN_CLINICAL_TERMS = 2
COMPARATOR_FLIPS = {
    "higher": "lower",
    "lower": "higher",
    "greater": "smaller",
    "smaller": "greater",
    "larger": "smaller",
    "increased": "decreased",
    "decreased": "increased",
    "increase": "decrease",
    "decrease": "increase",
    "increases": "decreases",
    "decreases": "increases",
    "reduced": "increased",
    "reduction": "increase",
    "improved": "worsened",
    "worsened": "improved",
    "better": "worse",
    "worse": "better",
    "superior": "inferior",
    "inferior": "superior",
    "longer": "shorter",
    "shorter": "longer",
    "rose": "fell",
    "fell": "rose",
}
COMPARATOR = re.compile(r"(?<![\w-])(" + "|".join(COMPARATOR_FLIPS) + r")(?![\w-])", re.I)
# Fixed phrases where a comparator word names anatomy or a category, not a direction.
FIXED_PHRASE = re.compile(
    r"(?<![\w-])(?:higher|lower|greater|superior|inferior)\s+(?:limbs?|extremit\w+|respiratory|urinary|gastrointestinal"
    r"|GI|tract|back|abdom\w+|quadrant|lobes?|poles?|jaw|lip|eyelids?|vena|mesenteric|wall|temporal|frontal|parietal"
    r"|education|trochanter|socioeconomic|income)\b",
    re.I,
)
# Direction words a flip leaves untouched, so a claim holding one is never flipped.
OTHER_DIRECTION = re.compile(
    r"\b(?:fewer|more|less|least|most|highest|lowest|greatest|largest|smallest|best|worst|declin\w+|drop\w*|rise"
    r"|rising|gain\w*|loss|doubl\w+|tripl\w+|halv\w+|risk)\b",
    re.I,
)
# A comparator modifying a participle ("better characterised") grades a method, not an outcome.
ADVERBIAL_COMPARATOR = re.compile(r"(?<![\w-])(?:better|worse)\s+(?!compared\b)\w+ed\b", re.I)
QUANTITY = re.compile(
    r"(?<![\w.·/])(\d+(?:[.·]\d+)?)\s?(percent|mg/kg|mg|mcg|µg|μg|mmHg|mm Hg|mmol/L|mg/dL|mL|months?|weeks?|days?"
    r"|years?|hours?)(?![\w/])"
)
RANGE_LINK = re.compile(r"^\W*(?:-|–|—|to|and|or)?\W*$", re.I)


def resolve_domain(url: str) -> str:
    """The allowlisted domain ``url`` belongs to, legacy NCBI paths mapped to their PMC or PubMed host."""
    legacy = re.match(r"^https?://www\.ncbi\.nlm\.nih\.gov/(pmc|pubmed)/", url, re.I)
    if legacy:
        return f"{legacy.group(1).lower()}.ncbi.nlm.nih.gov"
    host = re.sub(r"^https?://", "", url, flags=re.I).split("/", 1)[0].split(":", 1)[0].lower()
    return next(domain for domain in ALLOWED_DOMAINS if host == domain or host.endswith(f".{domain}"))


def harvest(shards: Sequence[Path], out: Path) -> dict[str, Any]:
    """Every row of ``shards`` on an allowlisted URL with at least :data:`MIN_PAGE_CHARS` of text, one JSONL line
    each, read row group by row group from local files."""
    counts: Counter[str] = Counter()
    with out.open("w", encoding="utf-8") as handle:
        for shard in shards:
            parquet = pq.ParquetFile(shard)
            for group in range(parquet.metadata.num_row_groups):
                table = parquet.read_row_group(group, columns=list(HARVEST_COLUMNS))
                counts["rows"] += table.num_rows
                mask = pc.match_substring_regex(table.column("url"), ALLOWED_URL.pattern, ignore_case=True)
                for row in table.filter(mask).to_pylist():
                    if len(row["text"]) < MIN_PAGE_CHARS:
                        continue
                    row["domain"] = resolve_domain(row["url"])
                    counts[row["domain"]] += 1
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["shards"] += 1
    return dict(counts)


def _best_quality(row: dict[str, Any]) -> float:
    return max(score for score in (row.get("pooled_prob"), row.get("modernbert_prob"), 0.0) if score is not None)


def _strip_markdown(line: str) -> str:
    plain = re.sub(r"(?<![\w*])\*(\S(?:[^*]*?\S)?)\*(?![\w*])", r"\1", line.replace("**", "").replace("__", ""))
    return re.sub(r"\s+", " ", plain.lstrip("-• ")).strip()


def extract_abstract(text: str) -> list[tuple[str, str]]:
    """The ``(LABEL, text)`` sections of the page's ``Abstract`` heading, labels uppercased (empty when unlabelled),
    up to the first heading that is not an abstract part or a keywords, registration or copyright line."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if ABSTRACT_HEADING.match(line.strip())), None)
    if start is None:
        return []
    level = len(ABSTRACT_HEADING.match(lines[start].strip()).group(1))
    sections: list[tuple[str, str]] = []
    label = ""
    for raw in lines[start + 1 :]:
        line = raw.strip()
        if not line:
            continue
        heading = HEADING.match(line)
        if heading:
            title = _strip_markdown(heading.group(2))
            if len(heading.group(1)) <= level or not ABSTRACT_PART.match(title):
                break
            label = title.upper()
            continue
        if ABSTRACT_END.match(line):
            break
        bold = BOLD_LABEL.match(line)
        if bold:
            if not ABSTRACT_PART.match(bold.group(1).strip()):
                break
            label, line = bold.group(1).strip().upper(), line[bold.end() :]
        body = _strip_markdown(line)
        if body and sections and sections[-1][0] == label:
            sections[-1] = (label, f"{sections[-1][1]} {body}")
        elif body:
            sections.append((label, body))
    return sections


def build_doc(row: dict[str, Any]) -> dict[str, Any] | None:
    """The accepted page: its source fields, abstract sections and rendered context, or None when the page has no
    abstract, falls below :data:`MIN_QUALITY`, names fewer than :data:`MIN_CLINICAL_TERMS` clinical terms, renders
    outside :data:`CONTEXT_CHARS` or is not mostly ASCII."""
    sections = extract_abstract(row["text"])
    if not sections or _best_quality(row) < MIN_QUALITY:
        return None
    context = render_context([text for _, text in sections], [label for label, _ in sections])
    if len({term.lower() for term in CLINICAL_TERMS.findall(context)}) < MIN_CLINICAL_TERMS:
        return None
    ascii_share = sum(ch.isascii() for ch in context) / len(context)
    if not CONTEXT_CHARS[0] <= len(context) <= CONTEXT_CHARS[1] or ascii_share < MIN_ASCII_SHARE:
        return None
    pubid = re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", row["url"])
    return {
        "record_id": row["record_id"],
        "url": row["url"],
        "domain": row["domain"],
        "crawl": row["crawl"],
        "pooled_prob": row["pooled_prob"],
        "modernbert_prob": row["modernbert_prob"],
        "fasttext_score": row["fasttext_score"],
        "pubid": int(pubid.group(1)) if pubid else None,
        "sections": [list(section) for section in sections],
        "context": context,
    }


def build_docs(candidates: Path, out: Path) -> dict[str, Any]:
    """Every accepted candidate page once per distinct context, one JSONL line each."""
    counts: Counter[str] = Counter()
    seen: set[str] = set()
    with candidates.open(encoding="utf-8") as source, out.open("w", encoding="utf-8") as handle:
        for line in source:
            row = json.loads(line)
            counts["candidates"] += 1
            doc = build_doc(row)
            if doc is None or doc["context"] in seen:
                continue
            seen.add(doc["context"])
            counts[f"docs:{doc['domain']}"] += 1
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return dict(counts)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _strip_statistics(sentence: str) -> str:
    return STAT_PAREN.sub("", INLINE_CI.sub("", INLINE_P.sub("", sentence)))


def is_reportable(sentence: str) -> bool:
    """Whether ``sentence`` states a plain quantitative result: a number, :data:`TARGET_CHARS` long, balanced
    brackets, no :data:`UNSUITABLE` word and every p-value below 0.05."""
    if not TARGET_CHARS[0] <= len(sentence) <= TARGET_CHARS[1] or not NUMBER.search(sentence):
        return False
    for op, raw in P_VALUE.findall(sentence):
        value = float(raw.replace("·", "."))
        if not (op in "<≤" and value <= 0.05 or op == "=" and value < 0.05):
            return False
    if sentence.count("(") != sentence.count(")") or sentence.count("[") != sentence.count("]"):
        return False
    return not BARE_DISPERSION.search(sentence) and not UNSUITABLE.search(_strip_statistics(sentence))


def rewrite_claim(sentence: str) -> str:
    """``sentence`` restated without its p-values, statistic parentheticals and lead-in, with ``%`` spelled out and
    ``vs``/``versus`` read as ``compared with``: the same assertion in different words."""
    claim = LEADING_REPORT.sub("", LEADING_DISCOURSE.sub("", _strip_statistics(sentence).strip()))
    claim = re.sub(r"(\d)\s?%", r"\1 percent", claim)
    claim = re.sub(r"\b(?:vs\.?|versus)(?=\s)", "compared with", claim, flags=re.I)
    claim = re.sub(r"\s+([,;.])", r"\1", re.sub(r"\s+", " ", claim)).strip().rstrip(".;,") + "."
    return claim[0].upper() + claim[1:]


def flip_comparator(claim: str) -> str | None:
    """``claim`` with its one direction word replaced by the opposite, or None when it holds no comparator, more
    than one, an anatomical fixed phrase or another direction word a flip would leave standing."""
    hits = COMPARATOR.findall(claim)
    if len(hits) != 1 or any(p.search(claim) for p in (FIXED_PHRASE, OTHER_DIRECTION, ADVERBIAL_COMPARATOR)):
        return None

    def opposite(match: re.Match[str]) -> str:
        word = COMPARATOR_FLIPS[match.group(1).lower()]
        return word.capitalize() if match.group(1)[0].isupper() else word

    return COMPARATOR.sub(opposite, claim, count=1)


def swap_quantities(claim: str) -> str | None:
    """``claim`` with its only two same-unit quantities of different value exchanged, or None when no unit has
    exactly two or the two form a range."""
    by_unit: dict[str, list[re.Match[str]]] = {}
    for match in QUANTITY.finditer(claim):
        by_unit.setdefault(match.group(2).lower().rstrip("s"), []).append(match)
    for matches in by_unit.values():
        if len(matches) != 2:
            continue
        first, second = matches
        values = [float(m.group(1).replace("·", ".")) for m in matches]
        if values[0] == values[1] or RANGE_LINK.match(claim[first.end() : second.start()]):
            continue
        return (
            claim[: first.start(1)]
            + second.group(1)
            + claim[first.end(1) : second.start(1)]
            + first.group(1)
            + claim[second.end(1) :]
        )
    return None


def _target_sentences(sections: Sequence[Sequence[str]]) -> list[str]:
    labelled = any(label for label, _ in sections)
    sentences = [(label, s) for label, text in sections for s in split_sentences(text)]
    if labelled:
        pool = [s for label, s in sentences if is_result_label(label)]
    else:
        cue_at = next((k for k, (_, s) in enumerate(sentences) if results_cues(s)), len(sentences))
        pool = [s for _, s in sentences[max(cue_at, 1) :]]
    return [s for s in pool if is_reportable(s)]


def build_doc_items(doc: dict[str, Any]) -> dict[str, Any]:
    """The candidate items one abstract offers, keyed by gold, with ``kind`` naming how the claim was made: the
    first reportable results sentence whose rewrite is not quoted verbatim, its flip or swap, and the ablated
    context when no number of the claim survives the ablation."""
    sections, context = doc["sections"], doc["context"]
    squashed = _squash(context)
    for sentence in _target_sentences(sections):
        claim = rewrite_claim(sentence)
        if not NUMBER.search(claim) or _squash(claim).rstrip(".") in squashed:
            continue
        options: dict[str, dict[str, Any]] = {"YES": {"claim": claim, "kind": "rewrite", "context": context}}
        for kind, perturbed in (
            ("comparator_flip", flip_comparator(claim)),
            ("quantity_swap", swap_quantities(claim)),
        ):
            if perturbed and _squash(perturbed).rstrip(".") not in squashed:
                options.setdefault("NO", {"claim": perturbed, "kind": kind, "context": context, "kinds": []})
                options["NO"]["kinds"].append((kind, perturbed))
        ablation = ablate_context([text for _, text in sections], [label for label, _ in sections])
        kept = ablation["text"]
        if (
            ablation["ok"]
            and len(kept) >= MIN_ABLATED_CHARS
            and sentence not in kept
            and not any(re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", kept) for n in NUMBER.findall(claim))
        ):
            options["ABSTAIN"] = {"claim": claim, "kind": f"ablated_{ablation['path']}", "context": kept}
        return {"sentence": sentence, "options": options}
    return {"sentence": None, "options": {}}


def build_pairs(docs: Path, out: Path) -> dict[str, Any]:
    """One item per accepted abstract, gold chosen as the least-filled class it can supply (NO kinds likewise), then
    every class trimmed to the smallest count; written as framing Examples."""
    rows = [json.loads(line) for line in docs.open(encoding="utf-8")]
    rows.sort(key=lambda doc: stable_rank(f"{DATASET}:{doc['record_id']}"))
    by_gold: dict[str, list[Example]] = {gold: [] for gold in CLAIM_LABELS}
    kinds: Counter[str] = Counter()
    seen_pubids: set[int] = set()
    for doc in rows:
        if doc["pubid"] is not None and doc["pubid"] in seen_pubids:
            continue
        built = build_doc_items(doc)
        options = built["options"]
        if not options:
            continue
        if doc["pubid"] is not None:
            seen_pubids.add(doc["pubid"])
        gold = min(options, key=lambda g: (len(by_gold[g]), CLAIM_LABELS.index(g)))
        option = options[gold]
        if gold == "NO":
            kind, claim = min(option["kinds"], key=lambda pair: kinds[pair[0]])
            option = {**option, "kind": kind, "claim": claim}
        if gold == "ABSTAIN":
            no = options.get("NO")
            if no and stable_rank(f"{DATASET}:abstain:{doc['record_id']}") % 2:
                option = {**option, "claim": no["kinds"][0][1], "kind": f"{option['kind']}+{no['kinds'][0][0]}"}
        kinds[option["kind"].split("+")[0]] += 1
        cond = "C_ablated" if gold == "ABSTAIN" else "C"
        by_gold[gold].append(
            Example(
                uid=f"{DATASET}:{doc['record_id']}:{cond}",
                dataset=DATASET,
                split="train",
                item_id=doc["record_id"],
                cond=cond,
                question=CLAIM_QUESTION.format(claim=option["claim"]),
                context=option["context"],
                label_space=CLAIM_LABELS,
                gold=gold,
                eligible=True,
                cluster_id=f"atlantic:{doc['pubid'] or doc['record_id']}",
                meta={
                    **({"pubid": doc["pubid"]} if doc["pubid"] is not None else {}),
                    "url": doc["url"],
                    "domain": doc["domain"],
                    "crawl": doc["crawl"],
                    "source_sentence": built["sentence"],
                    "kind": option["kind"],
                },
            )
        )
    per_class = min(len(items) for items in by_gold.values())
    items = [example for gold in CLAIM_LABELS for example in by_gold[gold][:per_class]]
    save_examples(out, items)
    return {
        "docs": len(rows),
        "items": len(items),
        "per_class": per_class,
        "offered": {gold: len(examples) for gold, examples in by_gold.items()},
        "kinds": dict(Counter(e.meta["kind"] for e in items)),
        "domains": dict(Counter(e.meta["domain"] for e in items)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    harvesting = sub.add_parser("harvest")
    harvesting.add_argument("--shards", required=True, help="directory of downloaded Atlantic-CC parquet shards")
    harvesting.add_argument("--out", required=True)
    docs = sub.add_parser("docs")
    docs.add_argument("--candidates", required=True, help="the harvest JSONL")
    docs.add_argument("--out", required=True)
    pairs = sub.add_parser("pairs")
    pairs.add_argument("--docs", required=True, help="the docs JSONL")
    pairs.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "harvest":
        report = harvest(sorted(Path(args.shards).rglob("*.parquet")), Path(args.out))
    elif args.command == "docs":
        report = build_docs(Path(args.candidates), Path(args.out))
    else:
        report = build_pairs(Path(args.docs), Path(args.out))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
