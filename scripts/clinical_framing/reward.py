"""Rank-safe rewards for an offline-GRPO group of one-token letters.

``r(a) = 1[a = gold] - ε (p(a) - 1[a = gold])^2`` with ε = 0.25. On probabilities
in ``[0, 1]`` a correct letter stays in ``[0.75, 1]`` and a wrong letter in
``[-0.25, 0]``, so correctness outranks calibration.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

RANK_SAFE_EPSILON = 0.25


def rank_safe_reward(correct: bool, probability: float, epsilon: float = RANK_SAFE_EPSILON) -> float:
    """Reward of one letter. ``correct`` is whether that letter is the gold option."""
    if not isinstance(correct, bool):
        raise ValueError("correct must be a bool")
    if not math.isfinite(probability):
        raise ValueError("probability is non-finite")
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    indicator = 1.0 if correct else 0.0
    return indicator - epsilon * (probability - indicator) ** 2


def build_group(
    rendered_or_pool_row: Mapping[str, Any] | Any,
    letter_probs: Sequence[float],
) -> dict[str, Any]:
    """One offline-GRPO row: every option letter, with its rank-safe reward.

    A pool row supplies ``messages``, ``letters`` and ``gold_index``. A rendered
    prompt supplies ``user_text``, ``letters`` and ``gold_index``. Probabilities
    follow ``letters`` and each lies in ``[0, 1]``.
    """
    prompt, letters, gold_index = _group_fields(rendered_or_pool_row)
    if len(letter_probs) != len(letters):
        raise ValueError("letter_probs and letters differ in length")
    probabilities = [float(probability) for probability in letter_probs]
    for probability in probabilities:
        if not math.isfinite(probability) or probability < -1e-8 or probability > 1.0 + 1e-6:
            raise ValueError("letter probability is outside [0, 1]")
    rewards = [rank_safe_reward(index == gold_index, probability) for index, probability in enumerate(probabilities)]
    return {
        "prompt": prompt,
        "completions": [[{"role": "assistant", "content": letter}] for letter in letters],
        "rewards": rewards,
    }


def _group_fields(rendered_or_pool_row: Mapping[str, Any] | Any) -> tuple[list[dict[str, str]], tuple[str, ...], int]:
    if isinstance(rendered_or_pool_row, Mapping):
        messages = rendered_or_pool_row["messages"]
        if (
            len(messages) != 1
            or messages[0].get("role") != "user"
            or not isinstance(messages[0].get("content"), str)
            or messages[0]["content"] == ""
        ):
            raise ValueError("pool row messages must be one non-empty user turn")
        prompt = [{"role": "user", "content": messages[0]["content"]}]
        letters = tuple(rendered_or_pool_row["letters"])
        gold_index = rendered_or_pool_row["gold_index"]
    else:
        user_text = rendered_or_pool_row.user_text
        if not isinstance(user_text, str) or user_text == "":
            raise ValueError("rendered prompt user_text is empty")
        prompt = [{"role": "user", "content": user_text}]
        letters = tuple(rendered_or_pool_row.letters)
        gold_index = rendered_or_pool_row.gold_index
    if not letters or not all(isinstance(letter, str) and letter for letter in letters):
        raise ValueError("letters must be non-empty strings")
    if isinstance(gold_index, bool) or not isinstance(gold_index, int):
        raise ValueError("gold_index must be an int")
    if gold_index < 0 or gold_index >= len(letters):
        raise ValueError("gold_index is outside letters")
    return prompt, letters, gold_index
