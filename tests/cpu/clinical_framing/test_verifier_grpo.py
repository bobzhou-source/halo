import dataclasses

import pytest

from scripts.clinical_framing.framing import Example, render
from scripts.clinical_framing.reasoning import build_reasoning_user_text
from scripts.clinical_framing.verifier_grpo import FAILURE_REWARD, score_verifier_reply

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
    exact = score_verifier_reply(rendered, _reply(gold, f'"{CONTEXT}"', 0.9), truncated=False)
    invented = score_verifier_reply(rendered, _reply(gold, '"Drug X cured every patient in the trial."', 0.9), False)
    assert exact.correct and invented.correct and invented.fabricated and not exact.fabricated
    assert exact.reward - invented.reward == pytest.approx(1.5)


def test_committing_on_an_undecidable_item_costs_the_revision_penalty_and_brier():
    rendered = _rendered("C_ablated", "ABSTAIN")
    abstain = rendered.letters[rendered.gold_index]
    commit = next(letter for letter in rendered.letters if letter != abstain)
    revised = score_verifier_reply(rendered, _reply(abstain, "none", 0.8), truncated=False)
    stuck = score_verifier_reply(rendered, _reply(commit, "none", 0.8), truncated=False)
    assert revised.reward == pytest.approx(1 - 0.04)
    assert stuck.reward == pytest.approx(0 - 0.64 - 0.25)
    assert score_verifier_reply(rendered, "<think>\nloop", truncated=True).reward == FAILURE_REWARD
