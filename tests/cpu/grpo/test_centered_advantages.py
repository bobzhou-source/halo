"""``centered`` advantages keep a proper scoring reward proper: over the outcome's distribution the truthful forecast
of a group earns the highest expected advantage, where the rank-based default favours the most extreme one."""

import math

import numpy as np
import pytest

from halo.trainers.grpo.objective.advantages import compute_group_advantages

_FORECASTS = [0.05, 0.3, 0.5, 0.7, 0.95]


def _log_score(probability: float, outcome: int) -> float:
    return math.log(probability if outcome else 1.0 - probability)


def _expected_advantages(method: str, truth: float) -> np.ndarray:
    """E over y ~ Bernoulli(truth) of each forecast's advantage in the group of ``_FORECASTS``."""
    by_outcome = {
        outcome: np.asarray(
            compute_group_advantages(
                [_log_score(p, outcome) for p in _FORECASTS], method, best_completion_emphasis=0.0
            )
        )
        for outcome in (0, 1)
    }
    return truth * by_outcome[1] + (1.0 - truth) * by_outcome[0]


@pytest.mark.parametrize("truth", [0.3, 0.5, 0.7])
def test_the_truthful_forecast_has_the_highest_expected_centered_advantage(truth):
    expected = _expected_advantages("centered", truth)
    assert _FORECASTS[int(np.argmax(expected))] == truth


def test_centered_advantages_are_the_rewards_minus_their_mean():
    rewards = [-0.1, -2.3, -0.7, -0.05]
    advantages = compute_group_advantages(rewards, "centered", best_completion_emphasis=0.0)
    assert advantages == pytest.approx([r - np.mean(rewards) for r in rewards], abs=1e-12)


def test_the_rank_default_favours_the_extreme_forecast_over_the_truthful_one():
    expected = _expected_advantages("quantile_norm", 0.7)
    assert _FORECASTS[int(np.argmax(expected))] == 0.95


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
