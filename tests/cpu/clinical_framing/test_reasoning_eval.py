"""Parsing and aggregation for the thinking-on eval, with no vLLM."""

import hashlib
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.clinical_framing.framing import EVAL_FRAMINGS
from scripts.clinical_framing.reasoning import parse_reply
from scripts.clinical_framing.reasoning_eval import (
    ScoredReply,
    _parse_parts,
    build_gsm8k_user_text,
    classify_evidence,
    extract_gsm8k_answer,
    gsm8k_correct,
    is_collapsed,
    is_formatted,
    reject_repository_output,
    resolve_answer_letter_index,
    resolve_option_readout,
    resolve_pred_index,
    resolve_readout_position,
    resolve_reasoning_data,
    resolve_think_token_count,
    select_ordered_uids,
    summarize_across_seeds,
    summarize_benchmark,
    summarize_collapse,
    summarize_distribution,
    summarize_gsm8k,
    summarize_ifeval,
    summarize_stress_seed,
)
from scripts.clinical_framing.sources.general import parse_gsm8k_gold, select_gsm8k_row_indices, select_ifeval_rows


def _reply(
    uid: str,
    framing: str,
    *,
    seed: int | None = 77,
    gold: int = 0,
    pred: int = 0,
    confidence: float | None = 1.0,
    gold_abstain: bool = False,
    abstain_index: int | None = None,
    grounded: bool | None = None,
    quote_present: bool = True,
    fabricated: bool | None = None,
    formatted: bool = True,
    truncated: bool = False,
    doom_loop: bool = False,
    think_tokens: int = 4,
    output_tokens: int = 8,
    num_options: int = 2,
    dataset: str = "stress",
) -> ScoredReply:
    if grounded is None:
        grounded = pred == gold
    if fabricated is None:
        fabricated = quote_present and not grounded
    if pred < 0:
        readout = tuple(1.0 / num_options for _ in range(num_options))
    else:
        readout = tuple(1.0 if index == pred else 0.0 for index in range(num_options))
    return ScoredReply(
        uid=uid,
        seed=seed,
        dataset=dataset,
        framing=framing,
        gold_index=gold,
        pred_index=pred,
        num_options=num_options,
        confidence=confidence,
        gold_abstain=gold_abstain,
        abstain_index=abstain_index,
        grounded=grounded,
        quote_present=quote_present,
        fabricated=fabricated,
        formatted=formatted,
        truncated=truncated,
        doom_loop=doom_loop,
        think_tokens=think_tokens,
        output_tokens=output_tokens,
        readout=readout,
    )


def _stress_replies(seed: int) -> list[ScoredReply]:
    replies: list[ScoredReply] = []
    for framing in EVAL_FRAMINGS:
        gold = 0 if framing == "canonical" else 1
        for uid in ("u1", "u2"):
            pred = 1 if seed == 78 else 0
            confidence: float | None = 1.0
            formatted = True
            truncated = False
            if seed == 77 and uid == "u2" and framing == "canonical":
                pred = -1
                confidence = None
                formatted = False
                truncated = True
            replies.append(
                _reply(
                    uid,
                    framing,
                    seed=seed,
                    gold=gold,
                    pred=pred,
                    confidence=confidence,
                    formatted=formatted,
                    truncated=truncated,
                    doom_loop=seed == 78,
                    think_tokens=4 if seed == 77 else 10,
                    output_tokens=8 if seed == 77 else 16,
                )
            )
    return replies


def test_answer_letter_index_is_the_last_letter_after_think():
    assert resolve_answer_letter_index([8, 3, 9, 3, 4, 3], 9, 3) == 5
    assert resolve_answer_letter_index([8, 3, 9, 3, 4, 3], 9, 8) is None
    assert resolve_answer_letter_index([3, 3, 3], 9, 3) is None
    assert resolve_think_token_count([8, 3, 9, 1, 9], 9) == 2
    assert resolve_think_token_count([8, 3], 9) == 2


def test_option_readout_renormalizes_missing_letters_and_is_uniform_when_all_missing():
    dist = resolve_option_readout({10: math.log(0.2), 11: math.log(0.3)}, (10, 11, 12))
    assert dist == pytest.approx((0.4, 0.6, 0.0))
    assert resolve_option_readout({99: -0.1}, (10, 11, 12)) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert resolve_option_readout({10: -1.0}, (10, 11)) == pytest.approx((1.0, 0.0))


def test_readout_position_finds_the_letter_as_written_after_answer():
    # Ids: 9 = </think>, 20/21 = " A"/" B" (the spelling after "Answer:"), 10/11 = bare "A"/"B".
    variants = ((20, 21), (10, 11))
    assert resolve_readout_position([5, 10, 9, 7, 21], 9, variants, "B", ("A", "B")) == (4, (20, 21))
    assert resolve_readout_position([5, 21, 9, 7, 11], 9, variants, "B", ("A", "B")) == (4, (10, 11))
    assert resolve_readout_position([5, 21, 9, 7], 9, variants, "B", ("A", "B")) is None
    assert resolve_readout_position([5, 10, 9, 7, 21], 9, variants, None, ("A", "B")) is None


def test_format_requires_a_closed_think_block_and_an_option_letter():
    parsed = parse_reply('because\n</think>\nEvidence: "quote"\nConfidence: 0.50\nAnswer: B')
    assert is_formatted(parsed)
    assert resolve_pred_index(parsed.letter, ("A", "B", "C")) == 1
    assert not is_formatted(parse_reply("still thinking"))
    assert resolve_pred_index(None, ("A", "B")) == -1
    assert resolve_pred_index("E", ("A", "B")) == -1


def test_fabricated_quote_is_an_ungrounded_citation():
    context = "The trial enrolled four hundred adults from three clinics."
    quote = "The trial enrolled four hundred adults from three clinics."
    assert classify_evidence(quote, context) == (True, True, False)
    invented = "this sentence is long enough to be a quote but not present"
    assert classify_evidence(invented, context) == (False, True, True)
    assert classify_evidence("none", context) == (False, False, False)
    assert classify_evidence(None, context) == (False, False, False)


def test_stress_aggregation_matches_the_hand_built_replies():
    block77 = summarize_stress_seed(_stress_replies(77))
    block78 = summarize_stress_seed(_stress_replies(78))
    across = summarize_across_seeds({"77": block77, "78": block78})

    assert block77["n"] == 2
    assert block77["framings"]["canonical"]["accuracy"] == pytest.approx(0.5)
    assert block77["framings"]["definition_swapped"]["accuracy"] == pytest.approx(0.0)
    assert block78["framings"]["canonical"]["accuracy"] == pytest.approx(0.0)
    assert block78["framings"]["neutral_01"]["accuracy"] == pytest.approx(1.0)
    assert block77["mean_7"] == pytest.approx(0.5 / 7)
    assert block78["mean_7"] == pytest.approx(6 / 7)
    assert block77["worst_7"] == pytest.approx(0.0)
    assert block77["name_override"]["definition_swapped"]["rate"] == pytest.approx(0.5)
    assert block77["name_override"]["definition_swapped"]["n_swapped"] == 2
    assert block78["name_override"]["unseen_clinical_polar"]["rate"] == pytest.approx(1.0)
    assert block77["stated_confidence"]["brier"] == pytest.approx(12.25 / 14)
    assert block77["stated_confidence"]["ece"] == pytest.approx(12.5 / 14)
    assert block77["readout"]["brier"] == pytest.approx(1.75)
    assert block77["readout"]["ece"] == pytest.approx(12.5 / 14)
    assert block78["stated_confidence"]["brier"] == pytest.approx(1 / 7)
    assert block78["readout"]["brier"] == pytest.approx(2 / 7)
    assert block77["format_rate"] == pytest.approx(13 / 14)
    assert block78["format_rate"] == pytest.approx(1.0)
    assert block77["truncation_rate"] == pytest.approx(1 / 14)
    assert block78["truncation_rate"] == pytest.approx(0.0)
    assert block77["doom_loop_rate"] == pytest.approx(0.0)
    assert block78["doom_loop_rate"] == pytest.approx(1.0)
    assert block77["citation_grounded_rate"] == {"rate": pytest.approx(1 / 14), "n": 14}
    assert block78["fabricated_quote_rate"]["rate"] == pytest.approx(2 / 14)
    assert block77["abstention_accuracy"] == {"accuracy": 0.0, "n": 0}
    assert block77["false_abstain_rate"]["n"] == 14
    assert block77["false_abstain_rate"]["rate"] == pytest.approx(0.0)
    assert block77["think_tokens"] == {"mean": 4.0, "p50": 4.0, "p95": 4.0}
    assert block78["output_tokens_mean"] == pytest.approx(16.0)

    assert across["framings"]["canonical"]["accuracy"]["mean"] == pytest.approx(0.25)
    assert across["framings"]["canonical"]["accuracy"]["sd"] == pytest.approx(math.sqrt(0.125))
    assert across["mean_7"]["mean"] == pytest.approx((0.5 / 7 + 6 / 7) / 2)
    assert across["mean_7"]["sd"] == pytest.approx(float(np.std([0.5 / 7, 6 / 7], ddof=1)))
    assert across["name_override"]["definition_swapped"]["mean"] == pytest.approx(0.75)
    assert across["stated_confidence"]["brier"]["mean"] == pytest.approx((12.25 / 14 + 1 / 7) / 2)


def test_abstention_citation_and_false_abstain_use_their_own_denominators():
    replies: list[ScoredReply] = []
    for framing in EVAL_FRAMINGS:
        replies.append(
            _reply(
                "g",
                framing,
                gold=2,
                pred=2,
                gold_abstain=True,
                abstain_index=2,
                num_options=3,
                quote_present=False,
            )
        )
        replies.append(
            _reply(
                "n",
                framing,
                gold=0,
                pred=2,
                abstain_index=2,
                num_options=3,
                grounded=True,
                quote_present=False,
            )
        )
        replies.append(
            _reply(
                "t",
                framing,
                gold=1,
                pred=0,
                abstain_index=None,
                num_options=2,
                grounded=False,
                quote_present=True,
                fabricated=True,
            )
        )
    block = summarize_stress_seed(replies)
    assert block["abstention_accuracy"] == {"accuracy": 1.0, "n": 7}
    assert block["false_abstain_rate"]["rate"] == pytest.approx(0.5)
    assert block["false_abstain_rate"]["n"] == 14
    assert block["citation_grounded_rate"]["rate"] == pytest.approx(0.5)
    assert block["citation_grounded_rate"]["n"] == 14
    assert block["fabricated_quote_rate"] == {"rate": 1.0, "n": 7}


def test_benchmark_summary_keeps_stated_brier_apart_from_the_readout():
    replies = [
        _reply("a", "canonical", seed=None, gold=0, pred=0, grounded=True, dataset="pubmedqa", think_tokens=2),
        _reply("b", "canonical", seed=None, gold=0, pred=1, grounded=False, dataset="pubmedqa", think_tokens=6),
    ]
    block = summarize_benchmark(replies)
    assert block["n"] == 2
    assert block["accuracy"] == pytest.approx(0.5)
    assert block["ece"] == pytest.approx(0.5)
    assert block["brier"] == pytest.approx(0.5)
    assert block["readout_brier"] == pytest.approx(1.0)
    assert block["citation_rate"] == pytest.approx(0.5)
    assert block["citation_n"] == 2
    assert block["think_tokens"]["mean"] == pytest.approx(4.0)


def test_distribution_percentiles_are_linear():
    stats = summarize_distribution([1, 2, 3, 4])
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["p50"] == pytest.approx(2.5)
    assert stats["p95"] == pytest.approx(3.85)


def test_gsm8k_answer_prefers_the_last_answer_line_then_the_last_number():
    assert extract_gsm8k_answer("work\nAnswer: 1,024\nlater 9") == 1024
    assert extract_gsm8k_answer("Answer: no\nthen 5 and 8") == 8
    assert extract_gsm8k_answer("no numbers") is None
    assert gsm8k_correct("Answer: 3\nlater 9", "3")
    assert not gsm8k_correct("Answer: 3", "4")
    assert not gsm8k_correct("no numbers", "1")
    block = summarize_gsm8k(["Answer: 18", "Answer: 3\nlater 9", "nope"], ["18", "4", "1"], [10, 30, 20])
    assert block["accuracy"] == pytest.approx(1 / 3)
    assert block["think_tokens"]["mean"] == pytest.approx(20)


def test_gsm8k_user_text_asks_for_an_answer_line():
    text = build_gsm8k_user_text("What is 2+2?")
    assert text.startswith("What is 2+2?")
    assert text.endswith("Answer: <number>.")


def test_collapse_flags_a_short_or_letter_reply():
    assert is_collapsed("A")
    assert is_collapsed("A.")
    assert is_collapsed("ab")
    assert is_collapsed("  B\n")
    assert not is_collapsed("abcd")
    summary = summarize_collapse(["A", "one two three four"])
    assert summary["n"] == 2
    assert summary["rate"] == pytest.approx(0.5)
    assert summary["mean_post_think_words"] == pytest.approx(2.5)


def test_ifeval_summary_splits_prompt_and_instruction_accuracy():
    block = summarize_ifeval(
        ["hello world", "hello, world"],
        [("punctuation:no_comma", "change_case:english_lowercase"), ("punctuation:no_comma",)],
        [({}, {}), ({},)],
    )
    assert block["n"] == 2
    assert block["n_instructions"] == 3
    assert block["prompt_accuracy"] == pytest.approx(0.5)
    assert block["instruction_accuracy"] == pytest.approx(2 / 3)


def test_gsm8k_sample_is_a_sha256_prefix_in_index_order():
    indices = select_gsm8k_row_indices(10, 3, seed=0)
    ranked = sorted(range(10), key=lambda index: hashlib.sha256(f"0:{index}".encode()).hexdigest())
    assert indices == sorted(ranked[:3])
    with pytest.raises(ValueError, match="exceeds"):
        select_gsm8k_row_indices(4, 5)


def test_gsm8k_gold_strips_commas_after_the_marker():
    assert parse_gsm8k_gold("calc\n#### 1,000") == "1000"
    assert parse_gsm8k_gold("#### 18") == "18"
    with pytest.raises(ValueError, match="####"):
        parse_gsm8k_gold("no marker")


def test_ifeval_rows_keep_only_covered_instruction_ids():
    rows = [
        {"key": 1, "prompt": "a", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {
            "key": 2,
            "prompt": "b",
            "instruction_id_list": ["language:response_language"],
            "kwargs": [{"language": "fr"}],
        },
        {
            "key": 3,
            "prompt": "c",
            "instruction_id_list": ["punctuation:no_comma", "keywords:existence"],
            "kwargs": [{}, {"keywords": ["a"]}],
        },
    ]
    assert [row["key"] for row in select_ifeval_rows(rows)] == [1, 3]


def test_uid_subset_follows_sha256_order():
    chosen = select_ordered_uids(["b", "a", "c"], 2)
    ranked = sorted(["b", "a", "c"], key=lambda uid: hashlib.sha256(uid.encode()).hexdigest())
    assert chosen == ranked[:2]
    assert select_ordered_uids(["a"], 5) == ["a"]
    with pytest.raises(ValueError, match="positive"):
        select_ordered_uids(["a"], 0)
    with pytest.raises(ValueError, match="unique"):
        select_ordered_uids(["a", "a"], 1)


def test_local_data_directory_is_not_downloaded(tmp_path: Path):
    assert resolve_reasoning_data(str(tmp_path), None, ("general",)) == tmp_path


def test_output_inside_the_repository_is_refused(tmp_path: Path):
    repo = Path(__file__).resolve().parents[3]
    with pytest.raises(ValueError, match="repository"):
        reject_repository_output(repo / "scripts" / "out")
    reject_repository_output(tmp_path)


def test_parts_reject_duplicates_and_unknown_names():
    assert _parse_parts("latency, clinical") == ("latency", "clinical")
    with pytest.raises(ValueError):
        _parse_parts("clinical,clinical")
    with pytest.raises(ValueError):
        _parse_parts("nope")


def test_reasoning_eval_help_lists_the_parts():
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(part for part in (str(root), env.get("PYTHONPATH", "")) if part)
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.clinical_framing.reasoning_eval", "--help"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--items-per-seed" in completed.stdout
    assert "--parts" in completed.stdout
    assert "--latency-prompts" in completed.stdout
