#!/usr/bin/env python
"""Hand values, the binned Murphy identity, and a cluster bootstrap on a known shift."""

import math

import numpy as np
import pytest

from forecasting.scoring import (
    LOG_SCORE_CLAMP,
    MALFORMED_FILL,
    MALFORMED_LOG_REWARD,
    N_BOOTSTRAP,
    bin_mean_probabilities,
    brier,
    diff_in_diff_cluster_bootstrap,
    ece,
    extract_prior,
    extract_probability,
    log_score,
    malformed_rate,
    murphy_decomposition,
    paired_cluster_bootstrap,
    paper_log_reward,
)


def test_extraction_takes_the_last_plain_decimal_in_range():
    assert extract_probability("see <answer>0.25</answer> then <answer>0.75</answer>") == 0.75
    assert extract_probability("  <answer> 0.5 </answer>") == 0.5
    assert extract_probability("<answer>.5</answer>") == 0.5
    assert extract_probability("<answer>0</answer>") == 0.0
    assert extract_probability("<answer>1</answer>") == 1.0
    assert extract_probability("<answer>1.000</answer>") == 1.0


@pytest.mark.parametrize(
    "content",
    [
        "",
        "no tag",
        "<answer>0.5",
        "<answer>70%</answer>",
        "<answer>1/2</answer>",
        "<answer>1.2</answer>",
        "<answer>-0.1</answer>",
        "<answer>+0.5</answer>",
        "<answer>0.5 extra</answer>",
        "<answer>1e-3</answer>",
        "<Answer>0.5</Answer>",
        "<answer></answer>",
        "earlier <answer>0.2</answer> then <answer>about 0.9</answer>",
    ],
)
def test_extraction_rejects_anything_but_a_plain_probability(content):
    assert extract_probability(content) is None


def test_a_probability_outside_the_answer_string_is_missing():
    assert extract_probability("The chance is high.") is None


@pytest.mark.parametrize(
    ("content", "prior"),
    [
        ("Prior: 0.3\nEvidence: none found\nUpdate: none\n<answer>0.3</answer>", 0.3),
        ("**Prior:** .25\nUpdate: up\n<answer>0.6</answer>", 0.25),
        ("- prior: 1\n<answer>0.9</answer>", 1.0),
        ("The prior is about 0.3, so <answer>0.4</answer>", None),
        ("Prior: 30%\n<answer>0.4</answer>", None),
        ("Prior: 1.5\n<answer>0.4</answer>", None),
    ],
)
def test_prior_is_the_decimal_on_a_prior_line(content, prior):
    assert extract_prior(content) == prior


def test_paper_log_reward_matches_the_clamped_log_score():
    assert paper_log_reward(None, 1) == MALFORMED_LOG_REWARD
    assert paper_log_reward(None, 0) == math.log(0.001)
    assert paper_log_reward(0.0, 1) == math.log(0.001)
    assert paper_log_reward(1.0, 0) == pytest.approx(math.log(0.001), rel=1e-12)
    assert paper_log_reward(0.8, 1) == math.log(0.8)
    assert paper_log_reward(0.8, 0) == pytest.approx(math.log(0.2), rel=1e-12)
    with pytest.raises(ValueError):
        paper_log_reward(1.5, 1)
    with pytest.raises(ValueError):
        paper_log_reward(0.5, 2)


def test_metrics_fill_malformed_forecasts_with_one_half():
    probabilities = [0.2, None, None]
    outcomes = [0, 1, 0]
    filled = [0.2, MALFORMED_FILL, MALFORMED_FILL]
    assert malformed_rate(probabilities) == pytest.approx(2 / 3)
    assert brier(probabilities, outcomes) == pytest.approx(brier(filled, outcomes))
    assert brier(probabilities, outcomes) == pytest.approx(((0.2 - 0) ** 2 + (0.5 - 1) ** 2 + (0.5 - 0) ** 2) / 3)
    expected_log = (math.log(1 - 0.2) + math.log(MALFORMED_FILL) + math.log(1 - MALFORMED_FILL)) / 3
    assert log_score(probabilities, outcomes) == pytest.approx(expected_log)


def test_log_score_clamps_zero_and_one():
    assert log_score([0.0, 1.0], [0, 1]) == pytest.approx(math.log(1.0 - LOG_SCORE_CLAMP))


def test_ece_and_murphy_match_hand_bins():
    # 0.2 -> bin 2, outcome 0; 0.8 -> bin 8, outcome 1; missing -> 0.5 in bin 5, outcome 1.
    probabilities = [0.2, 0.8, None]
    outcomes = [0, 1, 1]
    assert ece(probabilities, outcomes) == pytest.approx((0.2 + 0.2 + 0.5) / 3)
    reliability, resolution, uncertainty = murphy_decomposition(probabilities, outcomes)
    y_bar = 2 / 3
    assert uncertainty == pytest.approx(y_bar * (1 - y_bar))
    assert reliability == pytest.approx((0.2**2 + 0.5**2 + 0.2**2) / 3)
    assert resolution == pytest.approx(((0 - y_bar) ** 2 + (1 - y_bar) ** 2 + (1 - y_bar) ** 2) / 3)
    binned = bin_mean_probabilities(probabilities)
    assert brier(binned, outcomes) == pytest.approx(reliability - resolution + uncertainty)


def test_murphy_identity_holds_when_a_bin_holds_more_than_one_forecast():
    # Both sit in [0.2, 0.3). Their bin mean is 0.25, so the raw Brier score is not the identity.
    probabilities = [0.21, 0.29]
    outcomes = [0, 1]
    reliability, resolution, uncertainty = murphy_decomposition(probabilities, outcomes)
    binned = bin_mean_probabilities(probabilities)
    assert binned == pytest.approx([0.25, 0.25])
    assert brier(binned, outcomes) == pytest.approx(reliability - resolution + uncertainty)
    assert brier(probabilities, outcomes) != pytest.approx(reliability - resolution + uncertainty)


def _panel(rng: np.random.Generator, *, trained_shift: float):
    item_ids = []
    outcomes = []
    base = []
    trained = []
    for item in range(40):
        label = 1 if item < 20 else 0
        for _seed in range(3):
            item_ids.append(f"item-{item}")
            outcomes.append(label)
            base.append(float(np.clip(0.5 + rng.normal(0.0, 0.02), 0.05, 0.95)))
            center = 0.5 + trained_shift * (1.0 if label == 1 else -1.0)
            trained.append(float(np.clip(center + rng.normal(0.0, 0.02), 0.05, 0.95)))
    return base, trained, outcomes, item_ids


def test_cluster_bootstrap_detects_a_brier_shift_and_ignores_a_null():
    rng = np.random.default_rng(1)
    base, trained, outcomes, item_ids = _panel(rng, trained_shift=0.25)
    shifted = paired_cluster_bootstrap(base, trained, outcomes, item_ids)
    assert shifted.n_resamples == N_BOOTSTRAP
    assert shifted.n_clusters == 40
    assert shifted.mean_diff == pytest.approx(brier(trained, outcomes) - brier(base, outcomes))
    assert shifted.mean_diff < -0.05
    assert shifted.ci95[0] <= shifted.mean_diff <= shifted.ci95[1]
    assert shifted.ci95[1] < 0.0
    assert shifted.p_value < 0.05

    null = paired_cluster_bootstrap(base, base, outcomes, item_ids)
    assert null.mean_diff == 0.0
    assert null.p_value == 1.0
    assert null.ci95 == (0.0, 0.0)


def test_seeds_of_one_item_are_a_single_cluster():
    result = paired_cluster_bootstrap(
        [0.4, 0.6, 0.4],
        [0.2, 0.2, 0.8],
        [0, 0, 1],
        ["same", "same", "same"],
        n_resamples=20,
    )
    assert result.n_clusters == 1


def test_diff_in_diff_is_the_trained_shift_minus_the_control_shift():
    rng = np.random.default_rng(2)
    base, trained, outcomes, item_ids = _panel(rng, trained_shift=0.25)
    control = list(base)
    did = diff_in_diff_cluster_bootstrap(base, trained, control, outcomes, item_ids)
    paired = paired_cluster_bootstrap(base, trained, outcomes, item_ids)
    assert did.n_clusters == 40
    assert did.n_resamples == N_BOOTSTRAP
    assert did.mean_diff == pytest.approx(paired.mean_diff)
    assert did.ci95[1] < 0.0
    assert did.p_value < 0.05

    cancelled = diff_in_diff_cluster_bootstrap(base, trained, trained, outcomes, item_ids, n_resamples=50)
    assert cancelled.mean_diff == 0.0
    assert cancelled.p_value == 1.0


def test_a_missing_probability_bootstraps_as_one_half():
    explicit = paired_cluster_bootstrap([0.5, 0.4], [0.5, 0.2], [1, 0], ["a", "b"], n_resamples=30, rng_seed=3)
    filled = paired_cluster_bootstrap([None, 0.4], [None, 0.2], [1, 0], ["a", "b"], n_resamples=30, rng_seed=3)
    assert filled.mean_diff == pytest.approx(explicit.mean_diff)
    assert filled.ci95 == pytest.approx(explicit.ci95)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
