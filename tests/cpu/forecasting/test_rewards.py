#!/usr/bin/env python
"""Lexicographic shaping never inverts a primary, and the permuted-outcome control is deterministic."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from forecasting.prompts import EVIDENCE_HEADER
from forecasting.rewards import (
    MALFORMED_REWARD,
    NEUTRAL_SECONDARY,
    TIE_DELTA,
    build_offline_grpo_rows,
    evidence_mix,
    has_evidence,
    lexicographic_rewards,
    main,
    merge_secondary_scores,
    search_reward,
    tied_completion_indices,
)
from forecasting.scoring import MALFORMED_LOG_REWARD, paper_log_reward


def _violations(primary: list[float], secondary: list[float], shaped: list[float]) -> int:
    count = 0
    for i, (p_i, s_i, r_i) in enumerate(zip(primary, secondary, shaped, strict=True)):
        assert math.isfinite(r_i)
        for p_j, s_j, r_j in zip(primary, secondary, shaped, strict=True):
            if p_i < p_j and not r_i < r_j:
                count += 1
            if p_i == p_j and s_i < s_j and not (r_i < r_j):
                count += 1
    seen: dict[tuple[float, float], float] = {}
    for p, s, r in zip(primary, secondary, shaped, strict=True):
        key = (p, s)
        if key in seen:
            assert r == seen[key]
        else:
            seen[key] = r
    values = list(seen.values())
    if len(values) != len(set(values)):
        count += 1
    return count


def _group(rng: np.random.Generator, kind: int) -> tuple[list[float], list[float]]:
    n = int(rng.integers(1, 10))
    secondary = [float(rng.random()) for _ in range(n)]
    if int(rng.integers(0, 4)) == 0:
        # Exact secondary ties, which must stay tied when the primary also ties.
        secondary[int(rng.integers(0, n))] = secondary[0]
    if kind == 0:
        primary = [MALFORMED_LOG_REWARD] * n
    elif kind == 1:
        primary = [round(float(rng.uniform(-7.0, 0.0)), 4) for _ in range(n)]
    elif kind == 2:
        primary = [
            MALFORMED_LOG_REWARD if rng.random() < 0.5 else round(float(rng.uniform(-3.0, -0.01)), 4) for _ in range(n)
        ]
    else:
        base = float(rng.uniform(-2.0, -0.1))
        primary = [base] * n
        primary[int(rng.integers(0, n))] = base + 1e-12
    return primary, secondary


def test_shaping_preserves_primary_order_across_random_groups():
    rng = np.random.default_rng(0)
    inversions = 0
    for trial in range(200):
        primary, secondary = _group(rng, trial % 4)
        shaped = lexicographic_rewards(primary, secondary)
        inversions += _violations(primary, secondary, shaped)
    assert inversions == 0


def test_a_tiny_primary_gap_survives_the_worst_secondary():
    primary = [0.0, 0.0, 1e-12]
    secondary = [1.0, 0.0, 0.0]
    shaped = lexicographic_rewards(primary, secondary)
    assert shaped[2] > shaped[0] > shaped[1]


def test_secondaries_equal_up_to_float_noise_tie_instead_of_failing():
    primary = [-0.7, -0.7, -0.5]
    shaped = lexicographic_rewards(primary, [0.5199999999999999, 0.52, 0.0])
    assert shaped[0] == shaped[1] < shaped[2]


def test_malformed_ties_are_ordered_by_the_secondary_on_a_fixed_scale():
    assert TIE_DELTA >= 1e-4
    primary = [MALFORMED_LOG_REWARD, MALFORMED_LOG_REWARD, MALFORMED_LOG_REWARD, MALFORMED_LOG_REWARD]
    secondary = [0.2, 0.9, 0.2, 0.5]
    shaped = lexicographic_rewards(primary, secondary)
    assert shaped[1] > shaped[3] > shaped[0]
    assert shaped[0] == shaped[2]
    assert shaped[1] - shaped[2] == pytest.approx(TIE_DELTA * (0.9 - 0.2))


def test_shaping_rejects_a_secondary_outside_the_unit_interval():
    with pytest.raises(ValueError):
        lexicographic_rewards([0.0, -1.0], [0.0, 1.1])
    with pytest.raises(ValueError):
        lexicographic_rewards([0.0], [math.nan])


def _rollout(item_id: str, label: int, contents: list[str]) -> dict:
    return {
        "id": item_id,
        "label": label,
        "prompt": [{"role": "user", "content": f"Forecast {item_id}."}],
        "reasoning_effort": "medium",
        "completions": [
            [{"role": "assistant", "reasoning_content": "hidden", "content": content}] for content in contents
        ],
    }


def test_rows_use_the_answer_tag_and_shape_each_group_on_its_own():
    rollouts = [
        _rollout("a", 1, ["<answer>0.9</answer>", "no probability here"]),
        _rollout("b", 0, ["<answer>0.9</answer>", "<answer>0.1</answer>"]),
    ]
    # The first group is a malformed tie against a finite log score, so its secondary gap is not
    # the all-tie scale. The second group's primaries differ. Each group is shaped alone: the
    # all-malformed case below keeps TIE_DELTA even though this call also contains other gaps.
    tied = [
        _rollout("c", 1, ["nope", "also nope"]),
    ]
    rows = build_offline_grpo_rows(
        [*rollouts, *tied],
        [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        [1, 0, 1],
    )
    gap = paper_log_reward(0.9, 1) - MALFORMED_LOG_REWARD
    assert rows[0]["rewards"][0] - rows[0]["rewards"][1] > gap / 2
    assert rows[0]["rewards"][0] > rows[0]["rewards"][1]
    assert rows[1]["rewards"][1] > rows[1]["rewards"][0]
    assert rows[2]["rewards"][1] - rows[2]["rewards"][0] == pytest.approx(TIE_DELTA)
    assert rows[0]["reasoning_effort"] == "medium"
    assert "reasoning_content" in rows[0]["completions"][0][0]
    # The reward reads content only, so a probability that exists only in reasoning does not count.
    hidden = build_offline_grpo_rows(
        [
            {
                "id": "h",
                "label": 1,
                "prompt": [{"role": "user", "content": "q"}],
                "completions": [
                    [{"role": "assistant", "reasoning_content": "<answer>0.99</answer>", "content": "unsure"}]
                ],
            }
        ],
        [[0.5]],
        [1],
    )
    assert hidden[0]["rewards"][0] == pytest.approx(MALFORMED_LOG_REWARD)


def test_shuffle_outcomes_permutes_labels_across_items_and_repeats():
    rollouts = [
        _rollout("yes", 1, ["<answer>0.99</answer>"]),
        _rollout("no", 0, ["<answer>0.99</answer>"]),
    ]
    plain = build_offline_grpo_rows(rollouts, [[1.0], [1.0]], [1, 0])
    assert plain[0]["rewards"][0] > plain[1]["rewards"][0]
    swapped = None
    for seed in range(32):
        shuffled = build_offline_grpo_rows(rollouts, [[1.0], [1.0]], [1, 0], shuffle_outcomes_seed=seed)
        if shuffled[0]["rewards"][0] < shuffled[1]["rewards"][0]:
            again = build_offline_grpo_rows(rollouts, [[1.0], [1.0]], [1, 0], shuffle_outcomes_seed=seed)
            assert again[0]["rewards"] == shuffled[0]["rewards"]
            assert again[1]["rewards"] == shuffled[1]["rewards"]
            swapped = shuffled
            break
    assert swapped is not None
    assert swapped[0]["rewards"][0] == pytest.approx(plain[1]["rewards"][0])


def test_build_cli_joins_secondary_scores_on_id(tmp_path: Path):
    rollouts = tmp_path / "rollouts.jsonl"
    secondary = tmp_path / "secondary.jsonl"
    out = tmp_path / "out.jsonl"
    rollouts.write_text(
        json.dumps(_rollout("q", 1, ["<answer>0.7</answer>", "<answer>0.2</answer>"])) + "\n",
        encoding="utf-8",
    )
    secondary.write_text(json.dumps({"id": "q", "scores": [0.1, 0.9]}) + "\n", encoding="utf-8")
    main(["build", "--rollouts", str(rollouts), "--secondary", str(secondary), "--out", str(out)])
    row = json.loads(out.read_text(encoding="utf-8"))
    assert len(row["rewards"]) == 2
    assert row["rewards"][0] > row["rewards"][1]

    shuffled_out = tmp_path / "shuffled.jsonl"
    main(
        [
            "build",
            "--rollouts",
            str(rollouts),
            "--secondary",
            str(secondary),
            "--out",
            str(shuffled_out),
            "--shuffle-outcomes",
            "0",
        ]
    )
    # One item: a permutation cannot change its label, so the rewards match.
    assert json.loads(shuffled_out.read_text(encoding="utf-8"))["rewards"] == row["rewards"]


def test_tied_completions_are_the_ones_a_secondary_can_move():
    contents = [
        "<answer>0.3</answer>",
        "no answer",
        "<answer>0.30</answer>",
        "<answer>0.0005</answer>",
        "also none",
        "<answer>0.8</answer>",
        "<answer>0.0</answer>",
    ]
    completions = [
        [{"role": "assistant", "reasoning_content": "<answer>0.8</answer>", "content": c}] for c in contents
    ]
    # 0.3 = 0.30; two malformed; 0.0005 and 0.0 clamp to 0.001, which under label 1 also ties the malformed reward.
    assert tied_completion_indices(completions) == [0, 1, 2, 3, 4, 6]
    assert tied_completion_indices(completions[5:6] + completions[0:1]) == []


def test_merge_averages_the_terms_that_scored_and_falls_back_to_neutral(tmp_path: Path):
    whitecircle = {"a": [1.0, None, 0.0, None], "b": [0.5, 0.5, 0.5, 0.5]}
    judge = {"a": [0.4, 0.7, None, None], "b": [0.1, 0.2, 0.3, 0.4]}
    merged = merge_secondary_scores([whitecircle, judge], [1.0, 3.0])
    assert merged["a"] == pytest.approx([(1.0 + 3 * 0.4) / 4, 0.7, 0.0, NEUTRAL_SECONDARY])
    assert merged["b"] == pytest.approx([(0.5 + 3 * s) / 4 for s in (0.1, 0.2, 0.3, 0.4)])

    with pytest.raises(ValueError, match="different ids"):
        merge_secondary_scores([whitecircle, {"a": judge["a"]}], [1.0, 1.0])
    with pytest.raises(ValueError, match="completion counts"):
        merge_secondary_scores([whitecircle, {**judge, "b": [0.1]}], [1.0, 1.0])
    with pytest.raises(ValueError):
        merge_secondary_scores([{"a": [1.5]}], [1.0])

    paths = []
    for name, scores in (("wc", whitecircle), ("judge", judge)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps({"id": k, "scores": v}) + "\n" for k, v in scores.items()), encoding="utf-8"
        )
        paths.append(str(path))
    out = tmp_path / "merged.jsonl"
    main(["merge", "--scores", *paths, "--weights", "1", "3", "--out", str(out)])
    rows = {row["id"]: row["scores"] for row in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    assert rows["a"] == pytest.approx(merged["a"])


def _mix_rollout(item_id: str, evidence: bool) -> dict:
    user = f"Question {item_id}\n\n{EVIDENCE_HEADER}\n[1] x" if evidence else f"Question {item_id}"
    return {"id": item_id, "prompt": [{"role": "user", "content": user}]}


def test_evidence_mix_keeps_every_evidence_row_and_hits_the_share():
    rollouts = [_mix_rollout(str(index), index % 3 == 0) for index in range(30)]
    mixed = evidence_mix(rollouts, 0.75, seed=7)
    with_evidence = [row for row in mixed if has_evidence(row)]
    assert len(with_evidence) == 10
    assert len(mixed) - len(with_evidence) == 3
    assert [row["id"] for row in mixed] == sorted((row["id"] for row in mixed), key=int)
    assert mixed == evidence_mix(rollouts, 0.75, seed=7)


def test_evidence_mix_refuses_a_share_it_cannot_reach():
    rollouts = [_mix_rollout(str(index), index < 9) for index in range(10)]
    with pytest.raises(ValueError, match="without evidence wanted"):
        evidence_mix(rollouts, 0.5, seed=0)


@pytest.mark.parametrize(
    ("probability", "label", "clipped"),
    [(0.6, 1, 0.6), (0.6, 0, 0.4), (0.001, 1, 0.02), (0.999, 1, 0.98), (0.999, 0, 0.02)],
)
def test_search_reward_uses_brier_and_a_clipped_log_of_the_true_outcome(probability, label, clipped):
    assert search_reward(probability, label, forced=False, total_calls=0) == pytest.approx(
        -((probability - label) ** 2) + 0.25 * math.log(clipped)
    )


def test_search_reward_has_eight_free_calls_and_charges_for_forcing():
    baseline = search_reward(0.7, 1, forced=False, total_calls=0)
    assert search_reward(0.7, 1, forced=False, total_calls=8) == baseline
    assert search_reward(0.7, 1, forced=False, total_calls=9) == pytest.approx(baseline - 0.02)
    assert search_reward(0.7, 1, forced=False, total_calls=11) == pytest.approx(baseline - 0.06)
    assert search_reward(0.7, 1, forced=True, total_calls=11) == pytest.approx(baseline - 0.06 - 0.20)
    assert search_reward(None, 1, forced=False, total_calls=8) == -2.0
    assert search_reward(None, 0, forced=True, total_calls=11) == pytest.approx(-2.0 - 0.06 - 0.20)


@pytest.mark.parametrize(("forced", "total_calls"), [(False, 0), (False, 3), (True, 2), (True, 8)])
def test_the_search_reward_is_strictly_proper_and_ranks_malformed_last(forced, total_calls):
    grid = np.round(np.linspace(0.0, 1.0, 1001), 3)
    for q in np.round(np.linspace(0.005, 0.995, 199), 3):
        expected = [
            q * search_reward(p, 1, forced=forced, total_calls=total_calls)
            + (1 - q) * search_reward(p, 0, forced=forced, total_calls=total_calls)
            for p in grid
        ]
        best = int(np.argmax(expected))
        assert grid[best] == q
        assert sorted(expected)[-2] < expected[best]
    worst = min(search_reward(p, y, forced=forced, total_calls=total_calls) for p in grid for y in (0, 1))
    malformed = search_reward(None, 1, forced=forced, total_calls=total_calls)
    assert malformed < worst
    assert search_reward(None, 0, forced=False, total_calls=0) == MALFORMED_REWARD


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
