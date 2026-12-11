"""Rank-safe rewards stay ordered, and the offline-GRPO row matches the documented columns."""

import math

import numpy as np
import pytest

from scripts.clinical_framing.framing import Example, RenderedPrompt, build_messages, render
from scripts.clinical_framing.reward import RANK_SAFE_EPSILON, build_group, rank_safe_reward


def test_rank_safe_reward_endpoints():
    assert RANK_SAFE_EPSILON == 0.25
    assert rank_safe_reward(True, 1.0) == 1.0
    assert rank_safe_reward(True, 0.0) == 0.75
    assert rank_safe_reward(False, 0.0) == 0.0
    assert rank_safe_reward(False, 1.0) == -0.25
    assert rank_safe_reward(True, 0.5) == pytest.approx(0.9375)
    assert rank_safe_reward(False, 0.5) == pytest.approx(-0.0625)
    assert rank_safe_reward(True, 0.0) > rank_safe_reward(False, 1.0)


def test_rank_safe_reward_outranks_every_wrong_letter():
    rng = np.random.default_rng(20261211)
    for _draw in range(200):
        for n_options in (2, 3, 4):
            raw = rng.random(n_options)
            probabilities = raw / raw.sum()
            for gold in range(n_options):
                rewards = [rank_safe_reward(index == gold, float(probabilities[index])) for index in range(n_options)]
                correct = rewards[gold]
                assert 0.75 - 1e-12 <= correct <= 1.0 + 1e-12
                for index, reward in enumerate(rewards):
                    if index == gold:
                        continue
                    assert -0.25 - 1e-12 <= reward <= 1e-12
                    assert correct > reward, (probabilities, gold, rewards)


def test_rank_safe_reward_rejects_non_finite_inputs():
    with pytest.raises(ValueError, match="non-finite"):
        rank_safe_reward(True, math.nan)
    with pytest.raises(ValueError, match="non-finite"):
        rank_safe_reward(False, math.inf)
    with pytest.raises(ValueError, match="bool"):
        rank_safe_reward(1, 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="epsilon"):
        rank_safe_reward(True, 0.5, epsilon=math.nan)


def test_build_group_row_matches_the_offline_grpo_columns():
    rendered = RenderedPrompt(
        uid="item-1",
        dataset="pubmedqa",
        framing="canonical",
        user_text="Question:\nDoes it help?\n\nOptions:\nA. [YES]: yes\nB. [NO]: no\n\nRespond with only the letter of the correct option.",
        letters=("A", "B", "C"),
        names=("YES", "NO", "ABSTAIN"),
        definitions=("yes", "no", "abstain"),
        gold_index=0,
    )
    row = build_group(rendered, [0.5, 0.2, 0.3])
    assert set(row) == {"prompt", "completions", "rewards"}
    assert row["prompt"] == build_messages(rendered)
    assert row["prompt"] == [{"role": "user", "content": rendered.user_text}]
    assert row["completions"] == [
        [{"role": "assistant", "content": "A"}],
        [{"role": "assistant", "content": "B"}],
        [{"role": "assistant", "content": "C"}],
    ]
    assert row["rewards"][0] == max(row["rewards"])
    assert row["rewards"][0] > row["rewards"][1]
    assert row["rewards"][0] > row["rewards"][2]
    assert all(isinstance(reward, float) for reward in row["rewards"])


def test_build_group_from_a_rendered_example_uses_the_user_turn():
    example = Example(
        uid="pubmedqa:1",
        dataset="pubmedqa",
        split="test",
        item_id="1",
        cond="C",
        question="Does it help?",
        context="A trial reported a difference.",
        label_space=("YES", "NO"),
        gold="NO",
        eligible=True,
        cluster_id="pubmedqa:1",
        meta={},
    )
    rendered = render(example, "canonical", 0)
    row = build_group(rendered, [0.25, 0.75])
    assert row["prompt"] == build_messages(rendered)
    assert [turn[0]["content"] for turn in row["completions"]] == list(rendered.letters)
    assert row["rewards"][rendered.gold_index] == max(row["rewards"])


def test_build_group_from_a_pool_row_keeps_the_stored_user_turn():
    content = "Question:\nStored.\n\nRespond with only the letter of the correct option."
    row = build_group(
        {
            "messages": [{"role": "user", "content": content}],
            "letters": ["A", "B"],
            "gold_index": 1,
        },
        [0.0, 1.0],
    )
    assert row["prompt"] == [{"role": "user", "content": content}]
    assert row["completions"][1] == [{"role": "assistant", "content": "B"}]
    assert row["rewards"] == pytest.approx([0.0, 1.0])


def test_build_group_rejects_a_bad_group():
    pool = {"messages": [{"role": "user", "content": "Q"}], "letters": ["A", "B"], "gold_index": 0}
    with pytest.raises(ValueError, match="differ in length"):
        build_group(pool, [1.0])
    with pytest.raises(ValueError, match="outside"):
        build_group({**pool, "gold_index": 2}, [0.4, 0.6])
    with pytest.raises(ValueError, match="outside"):
        build_group(pool, [1.5, -0.5])
    with pytest.raises(ValueError, match="outside"):
        build_group(pool, [-0.1, 1.1])
    with pytest.raises(ValueError, match="int"):
        build_group({**pool, "gold_index": True}, [0.2, 0.8])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
