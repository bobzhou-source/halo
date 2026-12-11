"""Leakage assertions fire on injected overlap, and stress slices stay inside each dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.clinical_framing.build as build_module
from scripts.clinical_framing.framing import Example
from scripts.clinical_framing.splits import (
    clip_head_tail,
    clip_training_contexts,
    load_all_splits,
    select_ood_framing_subset,
    verify_split_leakage,
)


def _example(uid: str, dataset: str, *, eligible: bool = True) -> Example:
    return Example(
        uid=uid,
        dataset=dataset,
        split="test",
        item_id=uid,
        cond="C",
        question="Does the cited report answer it?",
        context="A short context.",
        label_space=("YES", "NO"),
        gold="YES",
        eligible=eligible,
        cluster_id=uid,
        meta={},
    )


def test_leakage_assertion_raises_on_injected_pmid_and_nct_overlap() -> None:
    empty_int: set[int] = set()
    empty_str: set[str] = set()
    with pytest.raises(AssertionError, match="pqa_artificial_pubmedqa"):
        verify_split_leakage({1}, {1}, empty_int, empty_int, empty_str, empty_str, empty_str)
    with pytest.raises(AssertionError, match="pqa_artificial_medhallu_all"):
        verify_split_leakage({1}, {2}, {1}, empty_int, empty_str, empty_str, empty_str)
    with pytest.raises(AssertionError, match="medhallu_disjoint_pubmedqa"):
        verify_split_leakage(empty_int, {5}, empty_int, {5}, empty_str, empty_str, empty_str)
    with pytest.raises(AssertionError, match="nli_train_test"):
        verify_split_leakage(empty_int, empty_int, empty_int, empty_int, {"NCT1"}, empty_str, {"NCT1"})
    with pytest.raises(AssertionError, match="nli_val_test"):
        verify_split_leakage(empty_int, empty_int, empty_int, empty_int, empty_str, {"NCT1"}, {"NCT1"})
    report = verify_split_leakage({1}, {2}, {3}, {4}, {"A"}, {"B"}, {"C"})
    assert all(count == 0 for count in report["overlaps"].values())
    assert report["sizes"]["pqa_artificial_pmids"] == 1
    assert report["sizes"]["nli_test_ncts"] == 1


def test_stress_subset_is_seeded_and_disjoint_per_dataset() -> None:
    examples: list[Example] = []
    for dataset, count in (("healthcontradict", 30), ("pubmedqa", 30), ("nli4ct_p", 30), ("medhallu_hard", 10)):
        for index in range(count):
            examples.append(_example(f"{dataset}:{index}", dataset, eligible=index % 7 != 0))
    first = select_ood_framing_subset(examples, per_ds=5, seed=77)
    assert [example.uid for example in first] == [
        example.uid for example in select_ood_framing_subset(examples, per_ds=5, seed=77)
    ]
    assert [example.uid for example in first] != [
        example.uid for example in select_ood_framing_subset(examples, per_ds=5, seed=78)
    ]
    assert len(first) == 15
    by_dataset: dict[str, list[Example]] = {}
    for example in first:
        assert example.eligible
        by_dataset.setdefault(example.dataset, []).append(example)
    assert set(by_dataset) == {"healthcontradict", "pubmedqa", "nli4ct_p"}
    assert len({example.uid for example in first}) == 15
    for rows in by_dataset.values():
        assert len(rows) == 5


def test_word_clip_keeps_head_and_tail() -> None:
    text = " ".join(f"w{index}" for index in range(10))
    clipped, count, did_clip = clip_head_tail(text, max_tokens=4)
    assert did_clip
    assert count == 10
    assert clipped == "w0 w1\n...\nw8 w9"
    same, count, did_clip = clip_head_tail("w0 w1", max_tokens=4)
    assert same == "w0 w1"
    assert count == 2
    assert not did_clip


class _WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        del add_special_tokens
        return text.split()

    def decode(self, token_ids: list[str], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(token_ids)

    def apply_chat_template(self, messages: list[dict[str, str]], **_kwargs: object) -> str:
        return messages[0]["content"]


def test_training_contexts_clip_to_the_prompt_budget() -> None:
    def make(uid: str, context: str) -> Example:
        return Example(
            uid=uid,
            dataset="pqa_artificial",
            split="train",
            item_id=uid,
            cond="C",
            question="Does it work?",
            context=context,
            label_space=("YES", "NO", "ABSTAIN"),
            gold="YES",
            eligible=True,
            cluster_id=uid,
            meta={},
        )

    short = make("short", "one two")
    long = make("long", " ".join(f"w{index}" for index in range(400)))
    clipped, lengths, changed = clip_training_contexts([short, long], _WordTokenizer(), max_prompt_tokens=200)
    assert changed == 1
    assert clipped[0].context == "one two"
    assert lengths["short"] <= 200
    assert lengths["long"] <= 200
    assert "..." in clipped[1].context


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def write_corpus(root: Path, *, pubmed_pubid: int = 2, overlap_train: bool = False) -> tuple[Path, Path]:
    items = root / "items"
    raw = root / "raw"
    ct_dir = raw / "nli4ct_p" / "training_data" / "CT json"
    ct_dir.mkdir(parents=True)
    for nct in ("NCT_TRAIN", "NCT_DEV", "NCT_TEST"):
        (ct_dir / f"{nct}.json").write_text(
            json.dumps({"Results": [f"{nct} line one", f"{nct} line two"]}),
            encoding="utf-8",
        )
    _write_jsonl(
        items / "pqa_artificial.jsonl",
        [
            {
                "item_id": "p-train",
                "question": "Does ciprofloxacin prevent occlusion?",
                "contexts": {"C": "full train context", "C_ablated": "ablated train context"},
                "gold": {"C": "YES", "C_ablated": "ABSTAIN"},
                "meta": {"pubid": 1, "sample_rank": 0},
            },
            {
                "item_id": "p-val",
                "question": "Does the valve repair reduce events?",
                "contexts": {"C": "full val context", "C_ablated": "ablated val context"},
                "gold": {"C": "NO", "C_ablated": "YES"},
                "meta": {"pubid": 9, "sample_rank": 2500},
            },
        ],
    )
    _write_jsonl(
        items / "pubmedqa.jsonl",
        [
            {
                "item_id": "u1",
                "question": "Is intubation impaired in flight?",
                "contexts": {"C": "pubmed context", "C_ablated": "pubmed ablated context"},
                "gold": {"C": "NO", "C_ablated": "MAYBE"},
                "meta": {"pubid": pubmed_pubid},
            }
        ],
    )
    _write_jsonl(
        items / "medhallu_hard.jsonl",
        [
            {
                "item_id": "m1",
                "question": "Is the cited mechanism supported?",
                "contexts": {"C": "medhallu context"},
                "gold": {"C": "YES"},
                "meta": {"pubid": 3, "in_pqa_labeled": False, "difficulty": "hard"},
            }
        ],
    )
    _write_jsonl(
        items / "healthcontradict.jsonl",
        [
            {
                "item_id": "h1",
                "question": "Is amygdalin an effective treatment?",
                "contexts": {"C_yes": "yes evidence", "C_no": "no evidence"},
                "gold": {"C_yes": "YES", "C_no": "NO"},
                "meta": {"question_id": 6, "C_yes_words": 2, "C_no_words": 2},
            }
        ],
    )
    _write_jsonl(
        items / "nli4ct_p.jsonl",
        [
            {
                "item_id": "n-test",
                "question": "The primary trial reported no lesions.",
                "contexts": {"premise": "premise text from the test file"},
                "gold": {"premise": "CONTRADICTION"},
                "meta": {
                    "primary_id": "NCT_TEST",
                    "secondary_id": None,
                    "uuid": "test-uuid",
                    "orig_uuid": "test-uuid",
                },
            }
        ],
    )
    train_rows = {
        "uuid-clean": {
            "Type": "Single",
            "Section_id": "Results",
            "Primary_id": "NCT_TRAIN",
            "Secondary_id": None,
            "Statement": "All patients improved.",
            "Label": "Entailment",
        }
    }
    if overlap_train:
        train_rows["uuid-overlap"] = {
            "Type": "Single",
            "Section_id": "Results",
            "Primary_id": "NCT_TEST",
            "Secondary_id": None,
            "Statement": "This statement reuses a test trial.",
            "Label": "Contradiction",
        }
    training = raw / "nli4ct_p" / "training_data"
    (training / "train.json").write_text(json.dumps(train_rows), encoding="utf-8")
    (training / "dev.json").write_text(
        json.dumps(
            {
                "uuid-dev": {
                    "Type": "Single",
                    "Section_id": "Results",
                    "Primary_id": "NCT_DEV",
                    "Secondary_id": None,
                    "Statement": "The secondary outcome was unchanged.",
                    "Label": "Contradiction",
                }
            }
        ),
        encoding="utf-8",
    )
    return items, raw


def test_loader_raises_on_injected_pmid_overlap(tmp_path: Path) -> None:
    items, raw = write_corpus(tmp_path, pubmed_pubid=1)
    with pytest.raises(AssertionError, match="pqa_artificial_pubmedqa"):
        load_all_splits(items, raw)


def test_loader_drops_injected_nct_overlap_and_reports_zero(tmp_path: Path) -> None:
    items, raw = write_corpus(tmp_path, overlap_train=True)
    splits, leakage = load_all_splits(items, raw)
    assert leakage["overlaps"]["nli_train_test"] == 0
    assert leakage["nli_train_skipped"] == 1
    train_nli = [example for example in splits["train"] if example.dataset == "nli4ct_p"]
    assert len(train_nli) == 1
    assert train_nli[0].meta["primary_id"] == "NCT_TRAIN"
    assert train_nli[0].gold == "ENTAILMENT"
    assert train_nli[0].context.startswith("Primary trial \u2014 Results:\n")
    assert "NCT_TRAIN line one" in train_nli[0].context
    val_nli = [example for example in splits["val"] if example.dataset == "nli4ct_p"]
    assert len(val_nli) == 1
    assert val_nli[0].gold == "CONTRADICTION"
    stress = select_ood_framing_subset(splits["test"], per_ds=250, seed=77)
    assert {example.dataset for example in stress} == {"healthcontradict", "pubmedqa", "nli4ct_p"}
    assert all(example.eligible for example in stress)
    assert all(example.meta.get("raw_gold") != "MAYBE" for example in stress)


def test_small_build_is_byte_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items, raw = write_corpus(tmp_path / "src")
    mmlu = [
        Example(
            uid="mmlu:0",
            dataset="mmlu",
            split="test",
            item_id="0",
            cond="anatomy",
            question="which chamber pumps blood into the aorta",
            context="left atrium left ventricle right atrium right ventricle",
            label_space=("A", "B", "C", "D"),
            gold="B",
            eligible=True,
            cluster_id="mmlu:anatomy",
            meta={"subject": "anatomy"},
        )
    ]
    monkeypatch.setattr(build_module, "load_mmlu_examples", lambda: mmlu)
    first = tmp_path / "a"
    second = tmp_path / "b"
    build_module.build_dataset(items, raw, Path("/tmp/nemo-tok"), first)
    build_module.build_dataset(items, raw, Path("/tmp/nemo-tok"), second)
    files = sorted(path.relative_to(first).as_posix() for path in first.rglob("*") if path.is_file())
    assert files
    assert files == sorted(path.relative_to(second).as_posix() for path in second.rglob("*") if path.is_file())
    for relative in files:
        assert (first / relative).read_bytes() == (second / relative).read_bytes()
    counts = json.loads((first / "audit" / "counts.json").read_text(encoding="utf-8"))
    for info in counts["train"].values():
        assert info["max_prompt_tokens"] <= 2048
    leakage = json.loads((first / "audit" / "leakage.json").read_text(encoding="utf-8"))
    assert all(count == 0 for count in leakage["overlaps"].values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
