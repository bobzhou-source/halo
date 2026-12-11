"""Hand-computed letter scores, name override, and the cluster bootstrap."""

import math

import numpy as np
import pytest

from scripts.clinical_framing.metrics import (
    accuracy,
    aurc,
    brier_score,
    cluster_bootstrap_ci,
    expected_calibration_error,
    name_override_rate,
    resolve_letter_distribution,
)


def test_accuracy_matches_a_three_item_case_and_rejects_a_shape_mismatch():
    assert accuracy([1, 0, 1], [1, 0, 0]) == pytest.approx(2 / 3)
    assert accuracy([], []) == 0.0
    with pytest.raises(ValueError, match="shape"):
        accuracy([1, 0], [1, 0, 0])


def test_brier_score_matches_hand_computed_rows():
    assert brier_score([[0.25, 0.75]], [1]) == pytest.approx(0.125)
    assert brier_score([[0.25, 0.75], [0.0, 1.0]], [1, 1]) == pytest.approx(0.0625)
    assert brier_score([[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]) == 0.0
    uniform = [[0.25, 0.25, 0.25, 0.25]]
    assert brier_score(uniform, [0]) == pytest.approx(0.75)
    assert brier_score([], []) == 0.0


def test_expected_calibration_error_on_one_bin_and_the_closed_edges():
    shared = [[0.9, 0.1], [0.9, 0.1]]
    assert expected_calibration_error(shared, [0, 1]) == pytest.approx(0.4)
    assert expected_calibration_error([[0.0, 1.0]], [0]) == 1.0
    assert expected_calibration_error([[0.0, 0.0]], [0]) == 1.0
    boundary = float(np.linspace(0.0, 1.0, 16)[1])
    assert expected_calibration_error([[boundary, 0.0]], [0]) == pytest.approx(14 / 15)
    above = float(np.nextafter(boundary, 1.0))
    # Bin 0 is closed at 1/15, so the boundary item stays alone and the next float is the next bin.
    closed_edge = 0.5 * abs(1.0 - boundary) + 0.5 * above
    same_bin = abs(0.5 - (boundary + above) / 2.0)
    assert closed_edge != pytest.approx(same_bin)
    assert expected_calibration_error([[boundary, 0.0], [above, 0.0]], [0, 1]) == pytest.approx(closed_edge)
    assert expected_calibration_error([], []) == 0.0


def test_aurc_integrates_from_coverage_zero():
    assert aurc([0.0, 1.0, 1.0], [0.1, 0.2, 0.3]) == pytest.approx(13 / 18)
    assert aurc([], []) == 0.0


def test_name_override_rate_on_items_whose_gold_index_moved():
    assert name_override_rate([0, 1, 0], [0, 1, 1], [0, 1, 0], [0, 0, 1]) == pytest.approx(0.5)
    assert name_override_rate([0, 1], [1, 0], [0, 1], [0, 1]) == 0.0
    assert name_override_rate([], [], [], []) == 0.0
    with pytest.raises(ValueError, match="shape"):
        name_override_rate([0, 1], [0], [0, 1], [0, 1])


def test_resolve_letter_distribution_is_a_masked_softmax():
    logprobs = {
        3: math.log(0.2),
        5: math.log(0.5),
        8: math.log(0.1),
        9: math.log(0.2),
    }
    probabilities, mass = resolve_letter_distribution(logprobs, [3, 5, 8])
    assert probabilities == pytest.approx((0.25, 0.625, 0.125))
    assert mass == pytest.approx(0.8)
    peaked, peaked_mass = resolve_letter_distribution({1: 0.0, 2: -1000.0}, [1, 2])
    assert peaked == pytest.approx((1.0, 0.0))
    assert peaked_mass == pytest.approx(1.0)
    with pytest.raises(ValueError, match="missing"):
        resolve_letter_distribution({3: 0.0}, [3, 5])
    with pytest.raises(ValueError, match="more than one"):
        resolve_letter_distribution({1: 0.0, 2: 0.0}, [1, 2])
    with pytest.raises(ValueError, match="distinct"):
        resolve_letter_distribution({1: -1.0}, [1, 1])
    with pytest.raises(ValueError, match="empty"):
        resolve_letter_distribution({}, [])
    with pytest.raises(ValueError, match="non-finite"):
        resolve_letter_distribution({1: math.nan}, [1])
    with pytest.raises(ValueError, match="above 0"):
        resolve_letter_distribution({1: 0.1}, [1])


def test_cluster_bootstrap_matches_an_independent_resample():
    assert cluster_bootstrap_ci([], lambda rows: 1.0) == {
        "point": 0.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
        "n_clusters": 0,
    }
    constant = [{"cluster_id": "only", "y": 1.0}]
    same = cluster_bootstrap_ci(constant, lambda rows: float(np.mean([row["y"] for row in rows])), n_boot=8, seed=1)
    assert same["point"] == same["ci_low"] == same["ci_high"] == 1.0
    # Insert cluster b before a so a bootstrap that forgot to sort the keys diverges.
    records = [
        {"cluster_id": "b", "y": 1.0},
        {"cluster_id": "a", "y": 1.0},
        {"cluster_id": "a", "y": 0.0},
    ]
    observed = cluster_bootstrap_ci(records, _mean_y, n_boot=32, seed=7)
    assert observed == pytest.approx(_independent_cluster_bootstrap(records, n_boot=32, seed=7))


def _mean_y(rows: list[dict[str, float]]) -> float:
    return float(np.mean([row["y"] for row in rows]))


def _independent_cluster_bootstrap(records: list[dict[str, float]], n_boot: int, seed: int) -> dict[str, float]:
    clusters: dict[str, list[dict[str, float]]] = {}
    for record in records:
        clusters.setdefault(str(record["cluster_id"]), []).append(record)
    keys = sorted(clusters)
    point = _mean_y(list(records))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, len(keys), size=len(keys))
        sample: list[dict[str, float]] = []
        for index in chosen:
            sample.extend(clusters[keys[int(index)]])
        draws[draw] = _mean_y(sample)
    return {
        "point": point,
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "n_clusters": len(keys),
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
