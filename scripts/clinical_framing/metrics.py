"""Letter-distribution scores for a clinical-framing run.

Accuracy, multi-class Brier, 15-bin ECE and AURC are the masked-option
definitions. Name-override is how often an adversarial framing keeps the
canonical prediction on items whose gold index moved.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

_LOGPROB_TOLERANCE = 1e-6


def accuracy(preds: Sequence[int] | np.ndarray, golds: Sequence[int] | np.ndarray) -> float:
    """Exact-match rate of class indices. An empty pair scores 0."""
    predicted = np.asarray(preds)
    gold = np.asarray(golds)
    if predicted.shape != gold.shape:
        raise ValueError("preds and golds differ in shape")
    if predicted.size == 0:
        return 0.0
    return float(np.mean(predicted == gold))


def brier_score(
    probs: np.ndarray | Sequence[Sequence[float]],
    targets: np.ndarray | Sequence[int] | Sequence[Sequence[float]],
) -> float:
    """Multi-class Brier score, the mean over items of ``sum_k (p_k - y_k)^2``.

    ``targets`` is a class index per row, or a one-hot matrix aligned with a
    rectangular ``probs``. An empty batch scores 0.
    """
    rows = _probability_rows(probs)
    gold = _gold_indices(targets, len(rows), rows)
    if not rows:
        return 0.0
    total = 0.0
    for row, label in zip(rows, gold, strict=True):
        one_hot = np.zeros(row.shape[0], dtype=np.float64)
        one_hot[int(label)] = 1.0
        total += float(np.sum((row - one_hot) ** 2))
    return total / len(rows)


def confidence_calibration_error(
    confidence: np.ndarray | Sequence[float], correct: np.ndarray | Sequence[bool], n_bins: int = 15
) -> float:
    """ECE of top-1 confidences against whether each prediction was correct. Bin 0 is closed at 0; later bins are
    ``(lo, hi]`` up to 1."""
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if confidence.shape != correct.shape or confidence.ndim != 1:
        raise ValueError("confidence and correct must be equal-length vectors")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    if not len(confidence):
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_items = float(len(confidence))
    for index in range(n_bins):
        lo, hi = float(edges[index]), float(edges[index + 1])
        in_bin = (confidence >= lo) & (confidence <= hi) if index == 0 else (confidence > lo) & (confidence <= hi)
        count = int(np.sum(in_bin))
        if count:
            gap = abs(float(np.mean(correct[in_bin])) - float(np.mean(confidence[in_bin])))
            ece += (count / n_items) * gap
    return float(ece)


def expected_calibration_error(
    probs: np.ndarray | Sequence[Sequence[float]],
    golds: np.ndarray | Sequence[int],
    n_bins: int = 15,
) -> float:
    """Top-1 ECE of probability rows (``confidence_calibration_error`` of each row's max)."""
    rows = _probability_rows(probs)
    gold = _gold_indices(golds, len(rows), rows)
    if not rows:
        return 0.0
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    confidence = np.array([float(np.max(row)) for row in rows], dtype=np.float64)
    predicted = np.array([int(np.argmax(row)) for row in rows], dtype=np.int64)
    return confidence_calibration_error(confidence, predicted == gold, n_bins)


def aurc(correct: Sequence[float] | np.ndarray, uncertainty: Sequence[float] | np.ndarray) -> float:
    """Area under the risk-coverage curve. Lower is better; an empty set scores 0.

    Items are ordered by increasing uncertainty. The curve starts at coverage 0
    with the risk of the first kept item, then integrates with the trapezoid rule.
    """
    hits = np.asarray(correct, dtype=np.float64)
    doubt = np.asarray(uncertainty, dtype=np.float64)
    if hits.shape != doubt.shape or hits.ndim != 1:
        raise ValueError("correct and uncertainty must be one value per item")
    n_items = int(hits.shape[0])
    if n_items == 0:
        return 0.0
    order = np.argsort(doubt, kind="mergesort")
    cumulative = np.cumsum(1.0 - hits[order]) / np.arange(1, n_items + 1, dtype=np.float64)
    coverage = np.arange(1, n_items + 1, dtype=np.float64) / float(n_items)
    coverage = np.concatenate((np.array([0.0]), coverage))
    risk = np.concatenate((np.array([cumulative[0]]), cumulative))
    return float(np.trapezoid(risk, coverage))


def name_override_rate(
    pred_canonical: Sequence[int] | np.ndarray,
    pred_adversarial: Sequence[int] | np.ndarray,
    gold_canonical: Sequence[int] | np.ndarray,
    gold_adversarial: Sequence[int] | np.ndarray,
) -> float:
    """Mean of ``pred_adversarial == pred_canonical`` where the gold index changed.

    Items whose gold index is unchanged are ignored. No such item scores 0.
    """
    predicted_canonical = np.asarray(pred_canonical)
    predicted_adversarial = np.asarray(pred_adversarial)
    gold_base = np.asarray(gold_canonical)
    gold_other = np.asarray(gold_adversarial)
    shapes = (
        predicted_canonical.shape,
        predicted_adversarial.shape,
        gold_base.shape,
        gold_other.shape,
    )
    if any(shape != shapes[0] for shape in shapes):
        raise ValueError("name_override_rate inputs differ in shape")
    if predicted_canonical.ndim != 1:
        raise ValueError("name_override_rate expects one index per item")
    if predicted_canonical.size == 0:
        return 0.0
    swapped = gold_base != gold_other
    if not np.any(swapped):
        return 0.0
    return float(np.mean(predicted_adversarial[swapped] == predicted_canonical[swapped]))


def cluster_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]]], float],
    cluster_key: str = "cluster_id",
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile interval from resampling whole clusters with replacement."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not records:
        return {"point": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_clusters": 0}

    clusters: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        clusters.setdefault(str(record[cluster_key]), []).append(dict(record))
    cluster_keys = sorted(clusters)
    n_clusters = len(cluster_keys)
    point = float(metric_fn([dict(record) for record in records]))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        sample: list[dict[str, Any]] = []
        for index in chosen:
            sample.extend(clusters[cluster_keys[int(index)]])
        draws[draw] = float(metric_fn(sample))
    return {
        "point": point,
        "ci_low": float(np.quantile(draws, alpha / 2.0)),
        "ci_high": float(np.quantile(draws, 1.0 - alpha / 2.0)),
        "n_clusters": n_clusters,
    }


def resolve_letter_distribution(
    logprobs: Mapping[int, float],
    letter_ids: Sequence[int],
) -> tuple[tuple[float, ...], float]:
    """Softmax of full-vocabulary log-probabilities over ``letter_ids``, and their mass.

    The mass is ``sum exp(logprob)`` on those ids, their share of the vocabulary
    before the letter softmax. Missing, duplicate, non-finite or non-logprob
    values raise.
    """
    if not letter_ids:
        raise ValueError("letter_ids is empty")
    if len(set(letter_ids)) != len(letter_ids):
        raise ValueError("letter_ids are not distinct")
    values: list[float] = []
    for token_id in letter_ids:
        if token_id not in logprobs:
            raise ValueError(f"logprobs is missing token id {token_id}")
        value = float(logprobs[token_id])
        if not np.isfinite(value):
            raise ValueError(f"logprob for token id {token_id} is non-finite")
        if value > _LOGPROB_TOLERANCE:
            raise ValueError(f"logprob for token id {token_id} is above 0")
        values.append(value)
    array = np.asarray(values, dtype=np.float64)
    shifted = array - np.max(array)
    weights = np.exp(shifted)
    normalizer = float(np.sum(weights))
    if not np.isfinite(normalizer) or normalizer <= 0.0:
        raise ValueError("letter logprobs have no probability mass")
    probabilities = tuple(float(weight / normalizer) for weight in weights)
    mass = float(np.sum(np.exp(array)))
    if not np.isfinite(mass) or mass > 1.0 + _LOGPROB_TOLERANCE:
        raise ValueError("letter logprobs sum to more than one")
    return probabilities, mass


def _probability_rows(probs: np.ndarray | Sequence[Sequence[float]]) -> list[np.ndarray]:
    if isinstance(probs, np.ndarray):
        if probs.ndim == 1:
            rows = [np.asarray(probs, dtype=np.float64)]
        elif probs.ndim == 2:
            rows = [np.asarray(probs[index], dtype=np.float64) for index in range(probs.shape[0])]
        else:
            raise ValueError("probabilities must be one row or a batch of rows")
    else:
        rows = []
        for row in probs:
            array = np.asarray(row, dtype=np.float64)
            if array.ndim != 1:
                raise ValueError("each probability row must be one-dimensional")
            rows.append(array)
    for index, row in enumerate(rows):
        if row.size < 1:
            raise ValueError(f"probability row {index} is empty")
        if not np.all(np.isfinite(row)):
            raise ValueError(f"probability row {index} is non-finite")
    return rows


def _gold_indices(
    targets: np.ndarray | Sequence[int] | Sequence[Sequence[float]],
    n_rows: int,
    rows: Sequence[np.ndarray],
) -> np.ndarray:
    array = np.asarray(targets)
    if array.ndim == 2:
        if array.shape[0] != n_rows:
            raise ValueError("targets and probabilities differ in length")
        gold = np.argmax(array, axis=1).astype(np.int64)
    elif array.ndim == 1:
        if array.shape[0] != n_rows:
            raise ValueError("targets and probabilities differ in length")
        if array.size and not np.issubdtype(array.dtype, np.integer):
            raise ValueError("targets must be class indices or one-hot rows")
        gold = array.astype(np.int64)
    else:
        raise ValueError("targets must be class indices or one-hot rows")
    for index, label in enumerate(gold):
        if int(label) < 0 or int(label) >= int(rows[index].shape[0]):
            raise ValueError(f"gold index {int(label)} is outside probability row {index}")
    return gold
