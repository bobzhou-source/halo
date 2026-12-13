import dataclasses

import pytest

from scripts.clinical_framing.framing import TEST_ADVERSARIAL_TAG_SET, Example, render
from scripts.clinical_framing.reasoning import build_reasoning_user_text
from scripts.clinical_framing.verifier_grpo import (
    FAILURE_REWARD,
    resolve_rollout_render,
    score_general_reply,
    score_verifier_reply,
)

CONTEXT = "Patients given drug X had fewer relapses than placebo at one year (p<0.01)."


def _rendered(cond: str, gold: str):
    example = Example(
        uid=f"pqa:1:{cond}",
        dataset="pubmedqa",
        split="train",
        item_id="1",
        cond=cond,
        context=CONTEXT,
        question="Does drug X reduce relapses?",
        gold=gold,
        label_space=("YES", "NO", "ABSTAIN"),
        eligible=True,
        cluster_id="1",
        meta={},
    )
    rendered = render(example, "canonical", 0)
    return dataclasses.replace(rendered, user_text=build_reasoning_user_text(rendered))


def _reply(letter: str, evidence: str, confidence: float) -> str:
    return f"<think>\nok\n</think>\nEvidence: {evidence}\nConfidence: {confidence:.2f}\nAnswer: {letter}"


def test_exact_quote_outranks_fabricated_quote_on_the_same_correct_answer():
    rendered = _rendered("C", "YES")
    gold = rendered.letters[rendered.gold_index]
    exact = score_verifier_reply(rendered, _reply(gold, f'"{CONTEXT}"', 0.9), truncated=False, think_tokens=10)
    invented = score_verifier_reply(
        rendered, _reply(gold, '"Drug X cured every patient in the trial."', 0.9), False, 10
    )
    assert exact.correct and invented.correct and invented.fabricated and not exact.fabricated
    assert exact.reward - invented.reward == pytest.approx(0.75)


def test_committing_on_an_undecidable_item_costs_the_revision_penalty_and_brier():
    rendered = _rendered("C_ablated", "ABSTAIN")
    abstain = rendered.letters[rendered.gold_index]
    commit = next(letter for letter in rendered.letters if letter != abstain)
    revised = score_verifier_reply(rendered, _reply(abstain, "none", 0.8), truncated=False, think_tokens=10)
    stuck = score_verifier_reply(rendered, _reply(commit, "none", 0.8), truncated=False, think_tokens=10)
    assert revised.reward == pytest.approx(1 - 0.04)
    assert stuck.reward == pytest.approx(0 - 0.64 - 0.25 - 0.25)
    assert score_verifier_reply(rendered, "<think>\nloop", truncated=True, think_tokens=10).reward == FAILURE_REWARD


def test_false_abstention_and_long_thinking_lose_reward():
    rendered = _rendered("C", "YES")
    gold = rendered.letters[rendered.gold_index]
    abstain = rendered.letters[2]
    assert score_verifier_reply(rendered, _reply(abstain, "none", 0.5), False, 10).reward == pytest.approx(-0.5)
    short = score_verifier_reply(rendered, _reply(gold, f'"{CONTEXT}"', 1.0), False, 400)
    long = score_verifier_reply(rendered, _reply(gold, f'"{CONTEXT}"', 1.0), False, 900)
    assert short.reward == pytest.approx(1.25) and long.reward == pytest.approx(1.15)


def test_math_reply_scores_the_final_number():
    assert score_general_reply("work\n</think>\nAnswer: 42", "42", False, 100).reward == 1.0
    assert score_general_reply("work\n</think>\nAnswer: 41", "42", False, 100).reward == 0.0
    assert score_general_reply("work\n</think>\nAnswer: 42", "42", True, 100).reward == FAILURE_REWARD
    assert score_general_reply("work\n</think>\nDone.", None, False, 100).reward == 0.0
    assert score_general_reply("work without an end", None, False, 100).reward == FAILURE_REWARD


def test_rollout_renders_use_no_evaluation_tag():
    framings = set()
    for item in range(200):
        example = Example(
            uid=f"nli4ct_p:{item}:premise",
            dataset="nli4ct_p",
            split="train",
            item_id=str(item),
            cond="premise",
            context=CONTEXT,
            question="Drug X reduced relapses.",
            gold="ENTAILMENT",
            label_space=("ENTAILMENT", "CONTRADICTION"),
            eligible=True,
            cluster_id="1",
            meta={},
        )
        rendered = resolve_rollout_render(example)
        framings.add(rendered.framing)
        if rendered.framing.startswith("train_"):
            assert TEST_ADVERSARIAL_TAG_SET.isdisjoint(rendered.names)
        assert rendered.definitions[rendered.gold_index] == "The clinical trial premise entails the statement."
    assert {"train_definition_swapped", "train_polarity_flipped", "train_arbitrary", "neutral_01"} <= framings
