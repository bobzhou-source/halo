"""Near-duplicate train items are dropped and distinct items are kept."""

from __future__ import annotations

import pytest

from scripts.clinical_framing.contamination import drop_contaminated
from scripts.clinical_framing.framing import Example


def _example(uid: str, question: str, context: str, dataset: str = "pqa_artificial") -> Example:
    return Example(
        uid=uid,
        dataset=dataset,
        split="train" if dataset == "pqa_artificial" else "test",
        item_id=uid,
        cond="C",
        question=question,
        context=context,
        label_space=("YES", "NO"),
        gold="YES",
        eligible=True,
        cluster_id=uid,
        meta={},
    )


def test_near_duplicate_context_is_dropped_and_distinct_is_kept() -> None:
    words = [f"w{index:02d}" for index in range(40)]
    near_words = words[:20] + ["changed"] + words[21:]
    eval_example = _example("eval-1", "should clinicians prefer surgery", " ".join(words), dataset="pubmedqa")
    near = _example("train-near", "did the arm reduce mortality", " ".join(near_words))
    distinct = _example(
        "train-distinct", "were markers collected early", " ".join(f"q{index:02d}" for index in range(40))
    )
    kept, report = drop_contaminated([near, distinct], [eval_example])
    assert [example.uid for example in kept] == ["train-distinct"]
    assert report["dropped"] == 1
    assert report["uids"] == ["train-near"]
    assert report["matches"][0]["reasons"] == ["context_13gram"]
    kept_again, report_again = drop_contaminated([near, distinct], [eval_example])
    assert [example.uid for example in kept_again] == ["train-distinct"]
    assert report_again == report


def test_shingles_do_not_sum_across_eval_items() -> None:
    words = [f"w{index:02d}" for index in range(40)]
    train = _example("train-span", "did the arm reduce mortality", " ".join(words))
    eval_head = _example("eval-head", "should clinicians prefer surgery", " ".join(words[:21]), dataset="pubmedqa")
    eval_tail = _example("eval-tail", "were markers collected early", " ".join(words[20:]), dataset="healthcontradict")
    kept, report = drop_contaminated([train], [eval_head, eval_tail])
    assert [example.uid for example in kept] == ["train-span"]
    assert report["dropped"] == 0


def test_exact_context_match_is_dropped_without_shingles() -> None:
    context = "Only nine words sit in this short context"
    kept, report = drop_contaminated(
        [_example("train-exact", "does the regimen alter renal clearance", context.upper())],
        [_example("eval-exact", "is the imaging finding clinically significant", context, dataset="pubmedqa")],
    )
    assert kept == []
    assert report["matches"][0]["reasons"] == ["exact_context"]


def test_question_shingle_jaccard_drops_a_near_copy() -> None:
    words = [f"q{index:02d}" for index in range(20)]
    eval_question = " ".join(words)
    train_question = " ".join(words[:-1] + ["changed"])
    distinct_question = " ".join(f"z{index:02d}" for index in range(20))
    kept, report = drop_contaminated(
        [
            _example("train-question", train_question, "alpha beta"),
            _example("train-other", distinct_question, "gamma delta"),
        ],
        [_example("eval-question", eval_question, "epsilon zeta", dataset="mmlu")],
    )
    assert [example.uid for example in kept] == ["train-other"]
    assert report["matches"][0]["reasons"] == ["question_8gram"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
