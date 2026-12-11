"""Proper scores and cluster-bootstrap comparisons for probabilistic forecasts.

A missing probability is filled with 0.5 for every metric and counted in the malformed rate.
ECE and the Murphy decomposition use the same ten equal-width bins on [0, 1].
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# log(0.001), about -6.9078. A completion with no probability receives this reward.
MALFORMED_LOG_REWARD = math.log(0.001)
# Metrics score a missing probability as an uninformative forecast.
MALFORMED_FILL = 0.5
# Paper reward clamps an extracted probability into this open interval before the log.
PROBABILITY_CLAMP = 0.001
# Log score clamps so a forecast of 0 or 1 stays finite. The reward clamp is separate.
LOG_SCORE_CLAMP = 1e-4
N_BINS = 10
N_BOOTSTRAP = 2000

_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_PRIOR_LINE = re.compile(r"^\W*prior\W*:?\s*\**\s*(\d*\.\d+|[01])\b", re.IGNORECASE | re.MULTILINE)
_PLAIN_DECIMAL = re.compile(r"^(?:\d+\.\d+|\d+|\.\d+)$")
_METRICS = ("brier", "log_score", "ece", "reliability", "resolution", "uncertainty")


class MurphyDecomposition(NamedTuple):
    """Binned Murphy terms. ``reliability - resolution + uncertainty`` is the binned Brier score."""

    reliability: float
    resolution: float
    uncertainty: float


@dataclass(frozen=True)
class ClusterBootstrap:
    """Observed metric difference, its percentile interval, and a two-sided bootstrap p-value."""

    mean_diff: float
    ci95: tuple[float, float]
    p_value: float
    n_clusters: int
    n_resamples: int


def _as_float(value: object, *, what: str) -> float:
    if isinstance(value, bool | str) or value is None:
        raise TypeError(f"{what} must be a real number, got {value!r}")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(f"{what} must be a real number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def _outcome(value: object) -> int:
    if isinstance(value, bool):
        raise TypeError(f"outcome must be 0 or 1, got {value!r}")
    number = _as_float(value, what="outcome")
    if number not in (0.0, 1.0):
        raise ValueError(f"outcome must be 0 or 1, got {value!r}")
    return int(number)


def _probabilities(values: Sequence[float | None]) -> np.ndarray:
    """Fill a missing probability with 0.5. Any other value must already lie in [0, 1]."""
    if len(values) == 0:
        raise ValueError("no probabilities to score")
    out = np.empty(len(values), dtype=np.float64)
    for index, value in enumerate(values):
        if value is None:
            out[index] = MALFORMED_FILL
            continue
        number = _as_float(value, what="probability")
        if number < 0.0 or number > 1.0:
            raise ValueError(f"probability must be in [0, 1] or None, got {value!r}")
        out[index] = number
    return out


def _outcomes(values: Sequence[int]) -> np.ndarray:
    if len(values) == 0:
        raise ValueError("no outcomes to score")
    return np.asarray([_outcome(value) for value in values], dtype=np.float64)


def _same_length(probabilities: Sequence[float | None], outcomes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    if len(probabilities) != len(outcomes):
        raise ValueError(
            f"probabilities and outcomes must be the same length, got {len(probabilities)} and {len(outcomes)}"
        )
    return _probabilities(probabilities), _outcomes(outcomes)


def _bin_index(probability: np.ndarray) -> np.ndarray:
    """Equal-width bins on [0, 1]: bin k is [k/10, (k+1)/10), and 1.0 lands in the last bin."""
    return np.clip(np.floor(probability * N_BINS).astype(np.int64), 0, N_BINS - 1)


def extract_probability(content: str) -> float | None:
    """Last ``<answer>...</answer>`` in the final answer text, or None.

    ``content`` is the assistant message, not ``reasoning_content``. The tag body must be a plain
    decimal in [0, 1] (no sign, percent, fraction, or surrounding words). Anything else is None.
    """
    if not isinstance(content, str):
        raise TypeError(f"content must be a string, got {type(content).__name__}")
    matches = _ANSWER_TAG.findall(content)
    if not matches:
        return None
    body = matches[-1].strip()
    if _PLAIN_DECIMAL.fullmatch(body) is None:
        return None
    value = float(body)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        return None
    return value


def extract_prior(content: str) -> float | None:
    """The decimal in [0, 1] on the last ``Prior:`` line of ``content``, or None."""
    matches = _PRIOR_LINE.findall(content)
    if not matches:
        return None
    value = float(matches[-1])
    return value if 0.0 <= value <= 1.0 else None


def paper_log_reward(p: float | None, y: int) -> float:
    """Proper log score of one forecast. None (no probability) yields ``MALFORMED_LOG_REWARD``.

    A probability in [0, 1] is clamped to [0.001, 0.999] before ``y log p + (1-y) log(1-p)``.
    """
    label = _outcome(y)
    if p is None:
        return MALFORMED_LOG_REWARD
    probability = _as_float(p, what="probability")
    if probability < 0.0 or probability > 1.0:
        raise ValueError(f"probability must be in [0, 1] or None, got {p!r}")
    probability = min(max(probability, PROBABILITY_CLAMP), 1.0 - PROBABILITY_CLAMP)
    if label == 1:
        return math.log(probability)
    return math.log(1.0 - probability)


def malformed_rate(probabilities: Sequence[float | None]) -> float:
    """Share of forecasts with no extracted probability."""
    if len(probabilities) == 0:
        raise ValueError("no probabilities to score")
    missing = 0
    for value in probabilities:
        if value is None:
            missing += 1
            continue
        number = _as_float(value, what="probability")
        if number < 0.0 or number > 1.0:
            raise ValueError(f"probability must be in [0, 1] or None, got {value!r}")
    return missing / len(probabilities)


def brier(probabilities: Sequence[float | None], outcomes: Sequence[int]) -> float:
    """Mean squared error after filling a missing probability with 0.5."""
    p, y = _same_length(probabilities, outcomes)
    return float(np.mean((p - y) ** 2))


def log_score(probabilities: Sequence[float | None], outcomes: Sequence[int]) -> float:
    """Mean log score after filling a missing probability with 0.5 and clamping to [1e-4, 1-1e-4]."""
    p, y = _same_length(probabilities, outcomes)
    p = np.clip(p, LOG_SCORE_CLAMP, 1.0 - LOG_SCORE_CLAMP)
    return float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def ece(probabilities: Sequence[float | None], outcomes: Sequence[int]) -> float:
    """Expected calibration error on ten equal-width bins, missing probabilities filled with 0.5.

    Bin k is [k/10, (k+1)/10), and a forecast of 1 belongs to the last bin. Empty bins are skipped.
    """
    p, y = _same_length(probabilities, outcomes)
    bins = _bin_index(p)
    total = 0.0
    n = len(p)
    for k in range(N_BINS):
        mask = bins == k
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        total += (n_k / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return float(total)


def murphy_decomposition(probabilities: Sequence[float | None], outcomes: Sequence[int]) -> MurphyDecomposition:
    """Reliability, resolution, and uncertainty on the same bins as :func:`ece`.

    Each bin contributes its mean forecast. On those binned forecasts the Murphy identity holds:
    ``brier(bin_mean_probabilities(...), outcomes) == reliability - resolution + uncertainty``.
    The raw Brier score of the unbinned probabilities adds the within-bin forecast variation, so the
    identity is a statement about the binned forecasts, not about every individual probability.
    """
    p, y = _same_length(probabilities, outcomes)
    bins = _bin_index(p)
    y_bar = float(y.mean())
    uncertainty = y_bar * (1.0 - y_bar)
    reliability = 0.0
    resolution = 0.0
    n = len(p)
    for k in range(N_BINS):
        mask = bins == k
        n_k = int(mask.sum())
        if n_k == 0:
            continue
        p_bar = float(p[mask].mean())
        y_bar_k = float(y[mask].mean())
        weight = n_k / n
        reliability += weight * (p_bar - y_bar_k) ** 2
        resolution += weight * (y_bar_k - y_bar) ** 2
    return MurphyDecomposition(reliability, resolution, uncertainty)


def bin_mean_probabilities(probabilities: Sequence[float | None]) -> list[float]:
    """Each forecast replaced by the mean of its equal-width bin (missing values filled with 0.5)."""
    p = _probabilities(probabilities)
    bins = _bin_index(p)
    out = p.copy()
    for k in range(N_BINS):
        mask = bins == k
        if bool(mask.any()):
            out[mask] = float(p[mask].mean())
    return [float(value) for value in out]


def _metric(name: str, probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    values = [float(value) for value in probabilities]
    labels = [int(value) for value in outcomes]
    if name == "brier":
        return brier(values, labels)
    if name == "log_score":
        return log_score(values, labels)
    if name == "ece":
        return ece(values, labels)
    decomposition = murphy_decomposition(values, labels)
    return getattr(decomposition, name)


def _cluster_rows(item_ids: Sequence[str]) -> list[np.ndarray]:
    """Rows that share an item id, seeds of that item included, in first-seen order."""
    if len(item_ids) == 0:
        raise ValueError("no item ids to cluster")
    groups: dict[str, list[int]] = {}
    for index, item_id in enumerate(item_ids):
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"item id must be a non-empty string, got {item_id!r}")
        groups.setdefault(item_id, []).append(index)
    return [np.asarray(indexes, dtype=np.int64) for indexes in groups.values()]


def _aligned(
    base: Sequence[float | None],
    trained: Sequence[float | None],
    outcomes: Sequence[int],
    item_ids: Sequence[str],
    control: Sequence[float | None] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray | None]:
    n = len(base)
    if not (n == len(trained) == len(outcomes) == len(item_ids)):
        raise ValueError("base, trained, outcomes and item ids must be the same length")
    if control is not None and len(control) != n:
        raise ValueError(f"control and base must be the same length, got {len(control)} and {n}")
    return (
        _probabilities(base),
        _probabilities(trained),
        _outcomes(outcomes),
        _cluster_rows(item_ids),
        None if control is None else _probabilities(control),
    )


def _statistic(
    index: np.ndarray,
    *,
    metric: str,
    base: np.ndarray,
    trained: np.ndarray,
    outcomes: np.ndarray,
    control: np.ndarray | None,
) -> float:
    """metric(trained) - metric(base), minus metric(control) - metric(base) when a control is given."""
    trained_metric = _metric(metric, trained[index], outcomes[index])
    base_metric = _metric(metric, base[index], outcomes[index])
    difference = trained_metric - base_metric
    if control is None:
        return difference
    control_metric = _metric(metric, control[index], outcomes[index])
    return difference - (control_metric - base_metric)


def _bootstrap(
    base: Sequence[float | None],
    trained: Sequence[float | None],
    outcomes: Sequence[int],
    item_ids: Sequence[str],
    *,
    metric: str,
    control: Sequence[float | None] | None,
    n_resamples: int,
    rng_seed: int,
) -> ClusterBootstrap:
    """Cluster bootstrap. Clusters are item ids; every seed of an item is drawn with it."""
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError(f"n_resamples must be a positive int, got {n_resamples!r}")
    if isinstance(rng_seed, bool) or not isinstance(rng_seed, int):
        raise ValueError(f"rng_seed must be an int, got {rng_seed!r}")
    base_p, trained_p, y, clusters, control_p = _aligned(base, trained, outcomes, item_ids, control)
    full = np.arange(len(base_p))
    observed = _statistic(full, metric=metric, base=base_p, trained=trained_p, outcomes=y, control=control_p)
    rng = np.random.default_rng(rng_seed)
    n_clusters = len(clusters)
    draws = np.empty(n_resamples, dtype=np.float64)
    for draw in range(n_resamples):
        chosen = rng.integers(0, n_clusters, n_clusters)
        index = np.concatenate([clusters[int(i)] for i in chosen])
        draws[draw] = _statistic(index, metric=metric, base=base_p, trained=trained_p, outcomes=y, control=control_p)
    low, high = np.quantile(draws, [0.025, 0.975])
    # Share of resamples on each side of 0, doubled: 1 when every resample is 0.
    p_value = min(1.0, 2.0 * min(float(np.mean(draws <= 0.0)), float(np.mean(draws >= 0.0))))
    return ClusterBootstrap(
        mean_diff=float(observed),
        ci95=(float(low), float(high)),
        p_value=float(p_value),
        n_clusters=n_clusters,
        n_resamples=n_resamples,
    )


def paired_cluster_bootstrap(
    base: Sequence[float | None],
    trained: Sequence[float | None],
    outcomes: Sequence[int],
    item_ids: Sequence[str],
    *,
    metric: str = "brier",
    n_resamples: int = N_BOOTSTRAP,
    rng_seed: int = 0,
) -> ClusterBootstrap:
    """Bootstrap of metric(trained) - metric(base), clustered by item id.

    Rows that share an item id are one cluster, so seeds of an item stay nested inside it and are
    never split across resamples. ``mean_diff`` is that difference on the original rows. ``ci95`` is
    the 2.5 and 97.5 percentiles of ``n_resamples`` cluster resamples (default 2,000). The two-sided
    p-value is twice the smaller share of resamples on either side of 0, capped at 1.
    """
    return _bootstrap(
        base,
        trained,
        outcomes,
        item_ids,
        metric=metric,
        control=None,
        n_resamples=n_resamples,
        rng_seed=rng_seed,
    )


def diff_in_diff_cluster_bootstrap(
    base: Sequence[float | None],
    trained: Sequence[float | None],
    control: Sequence[float | None],
    outcomes: Sequence[int],
    item_ids: Sequence[str],
    *,
    metric: str = "brier",
    n_resamples: int = N_BOOTSTRAP,
    rng_seed: int = 0,
) -> ClusterBootstrap:
    """Bootstrap of (trained - base) minus (control - base), clustered by item id.

    ``control`` is the falsification arm (the permuted-outcome model), aligned to the same rows as
    ``base`` and ``trained``. Clustering, the interval, and the p-value match
    :func:`paired_cluster_bootstrap`.
    """
    return _bootstrap(
        base,
        trained,
        outcomes,
        item_ids,
        metric=metric,
        control=control,
        n_resamples=n_resamples,
        rng_seed=rng_seed,
    )
