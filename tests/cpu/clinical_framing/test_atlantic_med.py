import json
from collections import Counter

import pytest

from scripts.clinical_framing.framing import load_examples
from scripts.clinical_framing.sources.atlantic_med import (
    build_doc,
    build_doc_items,
    build_pairs,
    extract_abstract,
    flip_comparator,
    is_reportable,
    rewrite_claim,
    swap_quantities,
)

PAGE = """# A trial of drug X

Some navigation text.

## Abstract

**Background:** Drug X is a new treatment for patients with chronic heart failure and its clinical benefit is unclear.
Earlier observational cohorts reported mixed outcomes, and no randomized comparison against placebo has been published.
**Methods:** We randomized 240 patients with heart failure to drug X or placebo for 12 months in a multicentre trial.
**Results:** All-cause mortality was {direction} in the drug X group than in the placebo group (8% vs. 15%, p = 0.01).
Adverse events were reported by 30 patients in the drug X group.
**Conclusions:** Drug X is a promising therapy for heart failure in this clinical population.

**Keywords:** heart failure; mortality.

## Introduction

Main text that is not part of the abstract.
"""


def _row(direction: str = "lower", index: int = 0) -> dict:
    return {
        "record_id": f"r{index}",
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{10_000 + index}/",
        "domain": "pubmed.ncbi.nlm.nih.gov",
        "crawl": "CC-MAIN-2026-21",
        "text": PAGE.format(direction=direction),
        "pooled_prob": 0.9,
        "modernbert_prob": None,
        "fasttext_score": 0.5,
    }


def test_abstract_extraction_reads_labelled_sections_and_stops_at_keywords():
    sections = extract_abstract(PAGE.format(direction="lower"))
    assert [label for label, _ in sections] == ["BACKGROUND", "METHODS", "RESULTS", "CONCLUSIONS"]
    assert sections[2][1].endswith("Adverse events were reported by 30 patients in the drug X group.")
    assert not any("Main text" in text or "Keywords" in text for _, text in sections)


def test_flip_replaces_the_one_direction_word_preserving_case():
    assert flip_comparator("Mortality was lower with drug X than placebo (8 percent).") == (
        "Mortality was higher with drug X than placebo (8 percent)."
    )
    assert flip_comparator("Increased uptake was seen in 40 percent.") == "Decreased uptake was seen in 40 percent."


@pytest.mark.parametrize(
    "claim",
    [
        "Mortality was lower and quality of life was better with drug X in 40 percent.",  # two comparators
        "Pain in the lower limb affected 40 percent of patients.",  # anatomy, not direction
        "Mortality was lower with drug X, with fewer deaths in 40 percent.",  # a direction word the flip leaves
        "Mortality affected 40 percent of patients.",  # no comparator
        "Dysfunction was better characterised by imaging in 60 percent.",  # grades a method, not an outcome
    ],
)
def test_flip_refuses_ambiguous_claims(claim):
    assert flip_comparator(claim) is None


def test_swap_exchanges_the_two_same_unit_quantities():
    assert swap_quantities("Response was 40 percent with drug X compared with 20 percent with placebo.") == (
        "Response was 20 percent with drug X compared with 40 percent with placebo."
    )
    assert swap_quantities("Patients received 10 mg in arm A and 20 mg in arm B for 6 months.") == (
        "Patients received 20 mg in arm A and 10 mg in arm B for 6 months."
    )


@pytest.mark.parametrize(
    "claim",
    [
        "Response rose from 20 percent to 40 percent.",  # a range: swapping keeps the meaning readable both ways
        "Response was 20 percent - 40 percent in all groups.",
        "Response was 20 percent in arm A and 20 percent in arm B.",  # equal values
        "Response was 20 percent, 30 percent and 40 percent in arms A, B and C.",  # three of one unit
        "Response was 20 percent after 6 months.",  # nothing to exchange
    ],
)
def test_swap_refuses_ranges_ties_and_ambiguity(claim):
    assert swap_quantities(claim) is None


@pytest.mark.parametrize(
    ("sentence", "reportable"),
    [
        ("Mortality was lower with drug X than placebo (8% vs. 15%, p = 0.01).", True),
        ("Mortality was lower with drug X than placebo (8% vs. 15%, p = 0.21).", False),
        ("Mortality was not lower with drug X than placebo (8% vs. 15%).", False),
        ("Mortality may be lower with drug X than placebo (8% vs. 15%).", False),
        ("Mortality was approximately 8% with drug X and 15% with placebo.", False),
        ("Mean (SD) age was 43 (15) years among the 120 enrolled patients.", False),
        ("Mortality was lower with drug X than with placebo in this trial.", False),
    ],
)
def test_reportable_sentences_state_a_significant_unhedged_number(sentence, reportable):
    assert is_reportable(sentence) is reportable


def test_rewrite_drops_statistics_and_lead_in_and_is_not_a_verbatim_quote():
    sentence = "We found that mortality was lower with drug X (8% vs. 15%; p < 0.001, 95% CI 0.4-0.9)."
    claim = rewrite_claim(sentence)
    assert claim == "Mortality was lower with drug X (8 percent compared with 15 percent)."
    assert claim.lower().rstrip(".") not in sentence.lower()
    assert rewrite_claim("Fullness was higher (MD, 7.4 mm; 95% CI: 6.0, 8.8) with drug X.") == (
        "Fullness was higher (MD, 7.4 mm) with drug X."
    )


def test_doc_items_contradict_or_omit_the_evidence():
    built = build_doc_items(build_doc(_row()))
    options = built["options"]
    assert built["sentence"].startswith("All-cause mortality was lower")
    assert options["YES"]["claim"] == (
        "All-cause mortality was lower in the drug X group than in the placebo group (8 percent compared with "
        "15 percent)."
    )
    no_claims = dict(options["NO"]["kinds"])
    assert no_claims["comparator_flip"].startswith("All-cause mortality was higher")
    assert "(15 percent compared with 8 percent)" in no_claims["quantity_swap"]
    ablated = options["ABSTAIN"]["context"]
    assert built["sentence"] not in ablated and "15%" not in ablated and "RESULTS" not in ablated
    assert ablated.startswith("BACKGROUND:") and "METHODS:" in ablated


def test_pairs_are_balanced_per_class_and_quote_their_source(tmp_path):
    docs = tmp_path / "docs.jsonl"
    rows = [build_doc(_row(direction, i)) for i, direction in enumerate(["lower", "higher"] * 6)]
    docs.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = build_pairs(docs, tmp_path / "pairs.jsonl")
    items = load_examples(tmp_path / "pairs.jsonl")
    assert Counter(item.gold for item in items) == {"YES": 4, "NO": 4, "ABSTAIN": 4}
    assert report["per_class"] == 4
    for item in items:
        if item.gold == "ABSTAIN":
            assert item.cond == "C_ablated" and item.meta["source_sentence"] not in item.context
        else:
            assert item.cond == "C" and item.meta["source_sentence"] in item.context
