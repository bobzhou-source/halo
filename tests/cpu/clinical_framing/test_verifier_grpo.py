import dataclasses
import itertools
import math

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from scripts.clinical_framing.framing import TEST_ADVERSARIAL_TAG_SET, Example, render
from scripts.clinical_framing.reasoning import build_reasoning_user_text, resolve_abstain_index
from scripts.clinical_framing.verifier_grpo import (
    CISPO_CLIP_HIGH,
    FAILURE_REWARD,
    MAX_COMPLETION_TOKENS,
    REWARD_BANDS,
    SHAPING_WEIGHTS,
    THINK_BUDGET_TOKENS,
    base_sampled_token_logprobs,
    build_optimizer,
    cispo_policy_loss,
    k3_kl,
    resolve_rollout_render,
    sampled_token_logprobs,
    score_general_reply,
    score_verifier_reply,
    shape_verifier_reward,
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


def _nli_rendered():
    example = Example(
        uid="nli4ct_p:1:premise",
        dataset="nli4ct_p",
        split="train",
        item_id="1",
        cond="premise",
        context=CONTEXT,
        question="Drug X reduced relapses.",
        gold="ENTAILMENT",
        label_space=("ENTAILMENT", "CONTRADICTION"),
        eligible=True,
        cluster_id="1",
        meta={},
    )
    rendered = render(example, "canonical", 0)
    return dataclasses.replace(rendered, user_text=build_reasoning_user_text(rendered))


def _band(tier: int) -> tuple[float, float]:
    return REWARD_BANDS.bases[tier], REWARD_BANDS.bases[tier] + REWARD_BANDS.width


def _letters(rendered):
    """(gold letter, wrong polar letter, abstain letter or None)."""
    abstain = resolve_abstain_index(rendered)
    wrong = next(i for i in range(len(rendered.letters)) if i not in (rendered.gold_index, abstain))
    abstain_letter = None if abstain is None else rendered.letters[abstain]
    return rendered.letters[rendered.gold_index], rendered.letters[wrong], abstain_letter


def test_reward_tiers_never_invert_across_the_shaping_grid():
    tiers: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
    for correct, fabricated, quote, mismatch in itertools.product((False, True), repeat=4):
        for confidence in [step / 20 for step in range(21)]:
            for think_tokens in range(0, 2001, 50):
                reward = shape_verifier_reward(correct, fabricated, float(quote), confidence, think_tokens, mismatch)
                tiers[2 * correct + (not fabricated)].append(reward)
    assert min(tiers[0]) > FAILURE_REWARD
    for tier in range(3):
        assert max(tiers[tier]) < min(tiers[tier + 1])
    for tier, rewards in tiers.items():
        low, high = _band(tier)
        assert low <= min(rewards) and max(rewards) <= high
        assert max(rewards) - min(rewards) == pytest.approx(REWARD_BANDS.width)


@pytest.mark.parametrize("rendered", [_rendered("C", "YES"), _nli_rendered()], ids=["pqa", "nli4ct"])
def test_correctness_and_grounding_outrank_every_secondary_term(rendered):
    gold, wrong, _ = _letters(rendered)
    invented = '"Drug X cured every patient in the trial."'
    fabricated_best = score_verifier_reply(rendered, _reply(gold, invented, 1.0), truncated=False, think_tokens=10)
    clean_worst = score_verifier_reply(rendered, _reply(gold, "none", 0.0), truncated=False, think_tokens=2000)
    wrong_best = score_verifier_reply(rendered, _reply(wrong, f'"{CONTEXT}"', 0.0), truncated=False, think_tokens=10)
    fabricated_worst = score_verifier_reply(rendered, _reply(gold, invented, 0.0), truncated=False, think_tokens=2000)
    assert fabricated_best.correct and fabricated_best.fabricated and clean_worst.correct
    assert not clean_worst.fabricated and not wrong_best.correct and not wrong_best.fabricated
    assert fabricated_best.reward < clean_worst.reward
    assert wrong_best.reward < fabricated_worst.reward
    assert _band(1)[0] <= wrong_best.reward <= _band(1)[1]


def test_false_abstention_stays_inside_the_wrong_clean_band():
    rendered = _rendered("C", "YES")
    _, wrong, abstain = _letters(rendered)
    abstained = score_verifier_reply(rendered, _reply(abstain, "none", 0.0), truncated=False, think_tokens=10)
    committed = score_verifier_reply(rendered, _reply(wrong, f'"{CONTEXT}"', 0.0), truncated=False, think_tokens=10)
    assert not abstained.correct and not abstained.fabricated
    assert _band(1)[0] <= abstained.reward <= _band(1)[1]
    assert abstained.reward == pytest.approx(committed.reward - REWARD_BANDS.width * SHAPING_WEIGHTS.abstention)


def test_committing_on_an_undecidable_item_lands_in_the_wrong_band_less_the_mismatch():
    rendered = _rendered("C_ablated", "ABSTAIN")
    abstain, commit, _ = _letters(rendered)
    revised = score_verifier_reply(rendered, _reply(abstain, "none", 1.0), truncated=False, think_tokens=10)
    stuck = score_verifier_reply(rendered, _reply(commit, f'"{CONTEXT}"', 0.0), truncated=False, think_tokens=10)
    assert revised.correct and revised.reward == pytest.approx(_band(3)[1])
    assert not stuck.correct
    assert stuck.reward == pytest.approx(_band(1)[1] - REWARD_BANDS.width * SHAPING_WEIGHTS.abstention)
    assert score_verifier_reply(rendered, "<think>\nloop", truncated=True, think_tokens=10).reward == FAILURE_REWARD


def test_missing_quote_and_long_thinking_lower_reward_within_the_tier():
    rendered = _rendered("C", "YES")
    gold, _, _ = _letters(rendered)
    quoted = score_verifier_reply(rendered, _reply(gold, f'"{CONTEXT}"', 1.0), False, THINK_BUDGET_TOKENS)
    bare = score_verifier_reply(rendered, _reply(gold, "none", 1.0), False, THINK_BUDGET_TOKENS)
    long = score_verifier_reply(rendered, _reply(gold, f'"{CONTEXT}"', 1.0), False, 2 * THINK_BUDGET_TOKENS)
    assert quoted.reward == pytest.approx(_band(3)[1])
    assert quoted.reward - bare.reward == pytest.approx(REWARD_BANDS.width * SHAPING_WEIGHTS.quote)
    assert quoted.reward - long.reward == pytest.approx(REWARD_BANDS.width * SHAPING_WEIGHTS.length)


def test_math_reply_scores_the_final_number():
    assert score_general_reply("work\n</think>\nAnswer: 42", "42", False, 100).reward == 1.0
    assert score_general_reply("work\n</think>\nAnswer: 41", "42", False, 100).reward == 0.0
    assert score_general_reply("work\n</think>\nAnswer: 42", "42", True, 100).reward == FAILURE_REWARD
    assert score_general_reply("work without an end", "42", False, 100).reward == FAILURE_REWARD


def _tiny_lora_model():
    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=64,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config).float().eval()
    lora = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
    return get_peft_model(model, lora)


def test_base_kl_reads_the_frozen_base_through_disable_adapter():
    model = _tiny_lora_model()
    ids = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(1))
    logp = sampled_token_logprobs(model, ids, 5)
    base = base_sampled_token_logprobs(model, ids, 5)
    assert not base.requires_grad and torch.equal(logp, base)
    assert k3_kl(logp, base).item() == 0.0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.5)
    moved = sampled_token_logprobs(model, ids, 5)
    assert torch.equal(base_sampled_token_logprobs(model, ids, 5), base)
    kl_base = k3_kl(moved, base)
    assert kl_base.item() > 0
    kl_base.backward()
    lora_grads = [p.grad for name, p in model.named_parameters() if "lora_A" in name]
    assert lora_grads and all(grad is not None and grad.abs().sum() > 0 for grad in lora_grads)
    assert all(p.grad is None for name, p in model.named_parameters() if "lora_" not in name)


def test_cispo_weight_is_the_detached_clipped_ratio():
    rollout = torch.full((5,), -2.0)
    log_ratio = torch.tensor([-7.0, -1.0, 0.1, 0.5, 7.0])
    logp = (rollout + log_ratio).requires_grad_()
    advantage = 0.7
    policy, clipped = cispo_policy_loss(logp, rollout, advantage)
    weight = torch.exp(log_ratio.clamp(-5.0, 5.0)).clamp(max=CISPO_CLIP_HIGH)
    assert weight[0].item() == pytest.approx(math.exp(-5.0)) and weight[-2].item() == pytest.approx(CISPO_CLIP_HIGH)
    policy.backward()
    torch.testing.assert_close(logp.grad, -advantage * weight / MAX_COMPLETION_TOKENS)
    assert policy.item() == pytest.approx((-advantage * (weight * logp.detach()).sum() / MAX_COMPLETION_TOKENS).item())
    assert clipped.item() == pytest.approx(2 / 5)


def test_build_optimizer_uses_the_lowered_first_moment():
    optimizer = build_optimizer([torch.nn.Parameter(torch.zeros(2))], 1e-5)
    assert optimizer.param_groups[0]["betas"] == (0.80, 0.99)
    assert optimizer.param_groups[0]["weight_decay"] == 0.0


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
