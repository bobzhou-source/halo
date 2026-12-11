"""Chronological splits and the contamination audit."""

import pytest

from forecasting.data import (
    NEAR_DUPLICATE_THRESHOLD,
    find_contamination,
    jaccard_text,
    removal_ids,
    select_dev_dates,
)


def _row(row_id: str, split: str, question: str) -> dict:
    return {"id": row_id, "split": split, "question": question}


def test_dev_dates_are_the_latest_whole_days_closest_to_the_target():
    dates = ["2025-01-01"] * 5 + ["2025-01-02"] * 4 + ["2025-01-03"] * 6 + ["2025-01-04"] * 3
    # Horizon day is ineligible. Latest eligible days: 6, then 10, then 15. Target 10 is exact.
    assert select_dev_dates(dates, "2025-01-04", target=10) == {"2025-01-02", "2025-01-03"}


def test_dev_dates_prefer_the_under_target_side_of_a_tie():
    dates = ["2025-01-01"] * 10 + ["2025-01-02"] * 10
    # 10 then 20 against a target of 10. Distance 0 beats distance 10.
    assert select_dev_dates(dates, "2025-01-03", target=10) == {"2025-01-02"}


def test_audit_flags_an_exact_normalized_duplicate():
    rows = [
        _row("train-1", "train", "Will the committee publish the rule?"),
        _row("test-1", "test", "  will the committee publish the rule. "),
    ]
    found = find_contamination(rows)
    assert found["counts"]["exact"]["train_test"] == 1
    assert found["counts"]["near"]["train_test"] == 0


def test_audit_flags_an_injected_near_duplicate_and_ignores_a_different_question():
    base = "Will the agency publish the revised guidance before the August recess?"
    near = base + " yes"
    other = "Will Brazil qualify for the 2026 world cup final?"
    assert jaccard_text(base, near) >= NEAR_DUPLICATE_THRESHOLD
    assert jaccard_text(base, other) < NEAR_DUPLICATE_THRESHOLD
    found = find_contamination(
        [
            _row("train-1", "train", base),
            _row("dev-1", "dev", near),
            _row("dev-2", "dev", other),
        ]
    )
    flagged = {frozenset((pair["id_a"], pair["id_b"])) for pair in found["flagged"]}
    assert frozenset(("train-1", "dev-1")) in flagged
    assert frozenset(("train-1", "dev-2")) not in flagged
    assert found["counts"]["near"]["train_dev"] == 1


@pytest.mark.parametrize("split", ["dev", "test", "fresh"])
def test_shifted_deadline_is_flagged_even_under_raw_threshold(split):
    question = "Will Siddaramaiah resign as the Chief Minister of Karnataka by December 31, 2024?"
    variant = "Will Siddaramaiah resign as the Chief Minister of Karnataka by March 15, 2025?"
    assert jaccard_text(question, variant) < NEAR_DUPLICATE_THRESHOLD
    found = find_contamination([_row("train-1", "train", question), _row("eval-1", split, variant)])
    assert found["counts"]["same_event"][f"train_{split}"] == 1
    assert removal_ids(found["flagged"]) == ({"train-1"}, set())


def test_same_event_does_not_mask_an_exchange_rate_strike():
    original = "Will the Indian Rupee (INR) exchange rate fall below 84.50 per US Dollar (USD) by November 1, 2024?"
    other = "Will the Indian Rupee (INR) exchange rate fall below 85.00 per US Dollar (USD) by March 1, 2025?"
    found = find_contamination([_row("train-1", "train", original), _row("dev-1", "dev", other)])
    assert found["counts"]["same_event"]["train_dev"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
