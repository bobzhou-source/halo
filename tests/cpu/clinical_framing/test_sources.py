"""The clinical-framing source builders on in-memory rows: evidence ablation, the MedHallu-to-PubMedQA join, the
exclusions of the derived item sets and the item-file bytes."""

import random

import pytest

from scripts.clinical_framing.sources import pqa_artificial
from scripts.clinical_framing.sources.items import GITHUB_FORMAT, PUBMED_FORMAT, serialize_items
from scripts.clinical_framing.sources.medhallu_hard import build_medhallu_hard_items
from scripts.clinical_framing.sources.pubmed import ablate_context, build_pqa_item, join_medhallu

BACKGROUND = "Statins are widely prescribed for the prevention of cardiovascular disease in adults."
METHODS = "We enrolled four hundred adults from three clinics and followed them for two years."
INTRO_1 = "Vitamin D deficiency is common in older adults living in northern latitudes."
INTRO_2 = "Low levels have been linked to falls and fractures in several cohort studies."
MEASURED = "We measured serum levels in two hundred residents of nursing homes."
FOLLOWED = "Residents were followed for one year."
CUE = "Deficiency was associated with a higher rate of falls."
CLOSING = "These results support routine screening."


def _pqa_row(pubid, question, decision="yes", contexts=None):
    return {
        "pubid": pubid,
        "question": question,
        "contexts": contexts or [BACKGROUND, METHODS, "Mortality fell."],
        "labels": ["BACKGROUND", "METHODS", "RESULTS"],
        "long_answer": "Long answer.",
        "final_decision": decision,
    }


def _med_row(question, knowledge, difficulty="hard"):
    return {
        "question": question,
        "knowledge": knowledge,
        "ground_truth": "Ground truth.",
        "difficulty": difficulty,
        "hallucinated_answer": "HALLUCINATED ANSWER TEXT",
        "category": "Misinterpretation",
    }


def test_label_path_keeps_real_labelled_sections_before_the_first_result():
    contexts = [BACKGROUND, "Some unlabelled text.", METHODS, "Mortality fell.", "Statins work."]
    labels = ["SUMMARY OF BACKGROUND DATA", "UNLABELLED", "METHODS", "RESULTS", "CONCLUSIONS"]
    ablation = ablate_context(contexts, labels)
    assert ablation == {
        "text": f"SUMMARY OF BACKGROUND DATA: {BACKGROUND}\nMETHODS: {METHODS}",
        "ok": True,
        "path": "label",
        "dropped_labels": ["UNLABELLED", "RESULTS", "CONCLUSIONS"],
        "kept_labels": ["SUMMARY OF BACKGROUND DATA", "METHODS"],
        "kept_words": 31,
    }
    row = {**_pqa_row(7, "Do statins work?", "no", contexts), "labels": labels}
    item = build_pqa_item("pubmedqa", row, ablation)
    assert item["contexts"] == {
        "C": f"SUMMARY OF BACKGROUND DATA: {BACKGROUND}\nSome unlabelled text.\nMETHODS: {METHODS}\n"
        "RESULTS: Mortality fell.\nCONCLUSIONS: Statins work.",
        "C_ablated": ablation["text"],
    }
    assert item["gold"] == {"C": "NO", "C_ablated": "ABSTAIN"}


def test_fallback_path_stops_at_the_first_cue_or_half_the_sentences(subtests):
    labels = ["INTRODUCTION", "UNLABELLED"]
    cases = {
        "half the sentences": (
            [f"{INTRO_1} {INTRO_2}", f"{MEASURED} {FOLLOWED} {CUE} {CLOSING}"],
            {
                "text": f"INTRODUCTION: {INTRO_1} {INTRO_2}\n{MEASURED}",
                "ok": True,
                "path": "fallback",
                "dropped_labels": [],
                "kept_labels": ["INTRODUCTION", "UNLABELLED"],
                "kept_words": 37,
            },
        ),
        "first cue": (
            [f"{INTRO_1} {INTRO_2}", f"{CUE} {MEASURED} {FOLLOWED} {CLOSING}"],
            {
                "text": f"INTRODUCTION: {INTRO_1} {INTRO_2}",
                "ok": True,
                "path": "fallback",
                "dropped_labels": ["UNLABELLED"],
                "kept_labels": ["INTRODUCTION"],
                "kept_words": 26,
            },
        ),
    }
    for name, (contexts, expected) in cases.items():
        with subtests.test(name):
            assert ablate_context(contexts, labels) == expected


def test_an_ablation_below_the_word_floor_adds_no_abstain_condition():
    row = {
        **_pqa_row(8, "Is it short?", contexts=["Short background.", "Results here."]),
        "labels": ["BACKGROUND", "RESULTS"],
    }
    ablation = ablate_context(row["contexts"], row["labels"])
    assert (ablation["ok"], ablation["text"], ablation["kept_words"]) == (False, "BACKGROUND: Short background.", 3)
    item = build_pqa_item("pubmedqa", row, ablation)
    assert item["contexts"] == {"C": "BACKGROUND: Short background.\nRESULTS: Results here."}
    assert item["gold"] == {"C": "YES"}


def _join_fixture():
    pqa = [
        _pqa_row(1, "Does aspirin prevent stroke?", contexts=["a1", "a2"]),
        _pqa_row(2, "Is coffee safe?", contexts=["c1"]),
        _pqa_row(3, "Is coffee safe?", contexts=["c2"]),
        _pqa_row(4, "Do statins help?", contexts=["s1"]),
        _pqa_row(5, "Do statins help?", contexts=["s1"]),
        _pqa_row(6, "Does zinc shorten colds?", contexts=["z1"]),
        _pqa_row(6, "Does zinc shorten colds?", contexts=["z2"]),
    ]
    med = [
        _med_row("Does aspirin prevent stroke?", ["a1", "a2"]),
        _med_row("  does ASPIRIN   prevent stroke? ", ["x"]),
        _med_row("Is coffee safe?", ["c2"]),
        _med_row("Do statins help?", ["s1"]),
        _med_row("Does zinc shorten colds?", ["z2"]),
        _med_row("Unknown question?", ["u"]),
    ]
    return pqa, med


def test_join_matches_disambiguates_by_knowledge_or_refuses(subtests):
    pqa, med = _join_fixture()
    expected = {
        "exact single pubid": {
            "method": "exact",
            "candidates": [0],
            "status": "matched",
            "pqa_index": 0,
            "knowledge_match": True,
        },
        "normalized question": {
            "method": "normalized",
            "candidates": [0],
            "status": "matched",
            "pqa_index": 0,
            "knowledge_match": False,
        },
        "disambiguated by knowledge": {
            "method": "exact",
            "candidates": [1, 2],
            "status": "matched",
            "pqa_index": 2,
            "knowledge_match": True,
            "disambiguated_by_knowledge": True,
        },
        "ambiguous": {
            "method": "exact",
            "candidates": [3, 4],
            "status": "ambiguous",
            "pqa_index": None,
            "knowledge_match": False,
        },
        "knowledge-equal row of one pubid": {
            "method": "exact",
            "candidates": [5, 6],
            "status": "matched",
            "pqa_index": 6,
            "knowledge_match": True,
        },
        "unmatched": {
            "method": None,
            "candidates": [],
            "status": "unmatched",
            "pqa_index": None,
            "knowledge_match": False,
        },
    }
    for (name, record), join in zip(expected.items(), join_medhallu(med, pqa), strict=True):
        with subtests.test(name):
            assert join == {**record, "n_candidates": len(record["candidates"])}


def test_medhallu_hard_keeps_matched_hard_rows_once_per_pubid():
    pqa = {
        "pqa_labeled": [_pqa_row(1, "First question?", "no")],
        "pqa_artificial": [_pqa_row(1, "First question?"), _pqa_row(2, "Second question?"), *_join_fixture()[0]],
    }
    med = {
        "pqa_labeled": [_med_row("First question?", [BACKGROUND])],
        "pqa_artificial": [
            _med_row("First question?", [BACKGROUND]),
            _med_row("Second question?", [BACKGROUND], difficulty="medium"),
            _med_row("Do statins help?", ["s1"]),
            _med_row("Second question?", [BACKGROUND], difficulty=" Hard "),
        ],
    }
    items = build_medhallu_hard_items(pqa, med)
    assert [(it["item_id"], it["meta"]["medhallu_split"], it["meta"]["medhallu_row"]) for it in items] == [
        ("medhallu_hard:1", "pqa_labeled", 0),
        ("medhallu_hard:2", "pqa_artificial", 3),
    ]
    assert [it["gold"] for it in items] == [{"C": "NO"}, {"C": "YES"}]
    assert b"HALLUCINATED" not in serialize_items(items, PUBMED_FORMAT)


def test_pqa_artificial_excludes_every_overlap_with_the_evaluation_sets(monkeypatch):
    monkeypatch.setattr(pqa_artificial, "N_PER_CLASS", 1)
    shared = [BACKGROUND, METHODS, "Mortality fell."]
    pqa = {
        "pqa_labeled": [_pqa_row(10, "Labelled question?")],
        "pqa_artificial": [
            _pqa_row(10, "Asked under a labelled pubid?", "no"),
            _pqa_row(11, "Ambiguous in MedHallu?", "no", shared),
            _pqa_row(12, "Ambiguous in MedHallu?", "yes", shared),
            _pqa_row(13, "labelled   QUESTION?"),
            _pqa_row(14, "Undecided?", "maybe"),
            _pqa_row(15, "Too short to ablate?", "no", ["Short background.", "Results here.", ""]),
            _pqa_row(16, "Eligible yes?"),
            _pqa_row(17, "Eligible no?", "no"),
            _pqa_row(20, "asked under a labelled pubid?", "no"),
        ],
    }
    med = {"pqa_labeled": [], "pqa_artificial": [_med_row("Ambiguous in MedHallu?", shared)]}
    items = pqa_artificial.build_pqa_artificial_items(pqa, med)
    assert sorted(it["item_id"] for it in items) == ["pqa_artificial:16", "pqa_artificial:17"]
    assert sorted(it["meta"]["sample_rank"] for it in items) == [0, 1]
    assert all(it["gold"]["C_ablated"] == "ABSTAIN" for it in items)


def _items():
    return [
        {"item_id": "d:2", "question": "Est-ce sûr?", "contexts": {"C": "a\u2028b\u2029c\x85d"}, "gold": {"C": "YES"}},
        {
            "item_id": "d:1",
            "question": "Q?",
            "contexts": {"C": "x", "C_ablated": "y"},
            "gold": {"C": "NO", "C_ablated": "ABSTAIN"},
        },
        {"item_id": "d:3", "question": "R?", "contexts": {"C": "z"}, "gold": {"C": "YES"}},
    ]


def test_serialization_bytes_are_exact_and_order_independent(subtests):
    expected = {
        "pubmed": (
            PUBMED_FORMAT,
            '{"item_id":"d:1","question":"Q?","contexts":{"C":"x","C_ablated":"y"},'
            '"gold":{"C":"NO","C_ablated":"ABSTAIN"}}\n'
            '{"item_id":"d:2","question":"Est-ce sûr?","contexts":{"C":"a\\u2028b\\u2029c\\u0085d"},"gold":{"C":"YES"}}\n'
            '{"item_id":"d:3","question":"R?","contexts":{"C":"z"},"gold":{"C":"YES"}}\n',
        ),
        "github": (
            GITHUB_FORMAT,
            '{"item_id": "d:1", "question": "Q?", "contexts": {"C": "x", "C_ablated": "y"}, '
            '"gold": {"C": "NO", "C_ablated": "ABSTAIN"}}\n'
            '{"item_id": "d:2", "question": "Est-ce sûr?", "contexts": {"C": "a\u2028b\u2029c\x85d"}, '
            '"gold": {"C": "YES"}}\n'
            '{"item_id": "d:3", "question": "R?", "contexts": {"C": "z"}, "gold": {"C": "YES"}}\n',
        ),
    }
    for name, (fmt, text) in expected.items():
        for seed in range(4):
            items = _items()
            random.Random(seed).shuffle(items)
            with subtests.test(fmt=name, seed=seed):
                assert serialize_items(items, fmt) == text.encode("utf-8")


def test_serialization_refuses_malformed_items(subtests):
    cases = {
        "duplicate item_id": ([*_items(), {**_items()[2]}], "duplicate item_id"),
        "gold without its context": (
            [{**_items()[2], "gold": {"C": "YES", "C_ablated": "ABSTAIN"}}],
            "contexts and gold name different conditions",
        ),
        "empty context": ([{**_items()[2], "contexts": {"C": ""}}], "empty question or context"),
        "empty question": ([{**_items()[2], "question": ""}], "empty question or context"),
    }
    for name, (items, message) in cases.items():
        with subtests.test(name), pytest.raises(ValueError, match=message):
            serialize_items(items, PUBMED_FORMAT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
