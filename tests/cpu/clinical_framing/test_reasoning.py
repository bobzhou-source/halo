"""The thinking-on reply parser, citation grounding, and the rank safety of the reasoning reward."""

import itertools

import pytest

from scripts.clinical_framing.framing import Example, render
from scripts.clinical_framing.reasoning import (
    EFFICIENCY_WEIGHT,
    FAILURE_REWARD,
    NO_EVIDENCE,
    ParsedReply,
    is_grounded,
    parse_reply,
    resolve_group_rewards,
    score_reply,
)

_QUOTE = "Mortality fell from 12% to 7% in the treated arm."


def _example(gold: str = "YES") -> Example:
    return Example(
        uid="ex:1",
        dataset="pqa_artificial",
        split="test",
        item_id="1",
        cond="C",
        question="Does the treatment lower mortality?",
        context=f"Patients were randomized. {_QUOTE} Follow-up was one year.",
        label_space=("YES", "NO", "ABSTAIN"),
        gold=gold,
        eligible=True,
        cluster_id="pubid:1",
        meta={},
    )


def _reply(letter: str | None, confidence: float | None, evidence: str | None) -> ParsedReply:
    return ParsedReply("thinking", "final", True, letter, confidence, evidence)


def test_parse_reply_reads_the_last_answer_lines_after_the_think_block():
    text = 'Answer: A maybe\n</think>Draft Answer: B\nEvidence: "x"\nConfidence: 85%\n**Answer:** C'
    reply = parse_reply(text)
    assert (reply.closed_thinking, reply.letter, reply.confidence, reply.evidence) == (True, "C", 0.85, "x")
    assert parse_reply('Evidence: "none"\nConfidence: 0.4\nAnswer: B').letter is None
    assert parse_reply('</think>Evidence: "None."\nConfidence: 1.7\nAnswer: b').evidence == NO_EVIDENCE
    assert parse_reply("</think>Confidence: 1.7\nAnswer: b").confidence is None


def test_grounding_needs_a_long_enough_verbatim_quote():
    context = render(_example(), "canonical").user_text
    assert is_grounded("\u201cmortality fell from 12% to 7%  in the treated arm\u201d.", context)
    assert not is_grounded("Mortality fell", context)
    assert not is_grounded("Mortality fell from 12% to 6% in the treated arm.", context)
    assert not is_grounded(NO_EVIDENCE, context)


def test_correctness_then_grounding_on_correct_replies_outrank_calibration_and_overrides():
    rendered = render(_example(), "polarity_flipped")  # names disagree with definitions, so overrides occur
    gold = rendered.letters[rendered.gold_index]
    wrong = [letter for letter in rendered.letters if letter != gold]
    tiers: dict[tuple[bool, bool], list[float]] = {}
    for letter, confidence, evidence in itertools.product(
        [gold, *wrong], [None, 0.0, 0.33, 0.5, 0.9, 1.0], [_QUOTE, "an invented sentence of some length", None]
    ):
        score = score_reply(rendered, _reply(letter, confidence, evidence), truncated=False)
        bonus = EFFICIENCY_WEIGHT if score.top_tier else 0.0
        tiers.setdefault((score.correct, score.grounded), []).append(score.primary + bonus)
        tiers.setdefault((score.correct, score.grounded), []).append(score.primary)
    order = [(True, True), (True, False), (False, True)]
    for upper, lower in itertools.pairwise(order):
        assert min(tiers[upper]) > max(tiers[lower]), (upper, lower)
    assert min(tiers[(True, False)]) > max(tiers[(False, False)])
    assert min(tiers[(False, True)] + tiers[(False, False)]) > FAILURE_REWARD


def test_failures_take_the_floor_reward():
    rendered = render(_example(), "canonical")
    gold = rendered.letters[rendered.gold_index]
    looping = ParsedReply("Let me check the evidence again.\n" * 6, "", True, gold, 1.0, _QUOTE)
    assert score_reply(rendered, looping, truncated=False).primary == FAILURE_REWARD
    assert score_reply(rendered, _reply(gold, 1.0, _QUOTE), truncated=True).failed
    assert score_reply(rendered, _reply(None, 1.0, _QUOTE), truncated=False).primary == FAILURE_REWARD


def test_abstain_gold_counts_none_as_grounded_and_an_invented_quote_as_not():
    rendered = render(_example(gold="ABSTAIN"), "canonical")
    gold = rendered.letters[rendered.gold_index]
    assert score_reply(rendered, _reply(gold, 0.9, NO_EVIDENCE), truncated=False).top_tier
    assert score_reply(rendered, _reply(gold, 0.9, _QUOTE), truncated=False).top_tier
    assert not score_reply(rendered, _reply(gold, 0.9, "an invented sentence of some length"), False).grounded


def test_efficiency_bonus_ranks_only_correct_grounded_replies_by_think_length():
    rendered = render(_example(), "canonical")
    gold = rendered.letters[rendered.gold_index]
    wrong = next(letter for letter in rendered.letters if letter != gold)
    scores = [
        score_reply(rendered, _reply(gold, 1.0, _QUOTE), False),
        score_reply(rendered, _reply(gold, 1.0, _QUOTE), False),
        score_reply(rendered, _reply(gold, 1.0, _QUOTE), False),
        score_reply(rendered, _reply(wrong, 0.0, _QUOTE), False),
    ]
    rewards = resolve_group_rewards(scores, [900, 300, 600, 10])
    extras = [reward - score.primary for reward, score in zip(rewards, scores, strict=True)]
    assert extras == pytest.approx([0.0, EFFICIENCY_WEIGHT, EFFICIENCY_WEIGHT / 2, 0.0])
    with pytest.raises(ValueError):
        resolve_group_rewards(scores, [1, 2])
