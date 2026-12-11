"""Fresh-market filters, the due-date rule, and deterministic sampling."""

from datetime import UTC, date, datetime

import pytest

from forecasting.fresh import (
    choose_ids,
    collapse_near_duplicates,
    forecast_due_date,
    horizon_reject_reason,
    plain_text,
    reject_reason,
    select_markets,
    to_row,
)


def _ms(day: str) -> int:
    stamp = datetime.fromisoformat(day).replace(tzinfo=UTC)
    return int(stamp.timestamp() * 1000)


def _market(**extra) -> dict:
    market = {
        "id": "m1",
        "outcomeType": "BINARY",
        "resolution": "YES",
        "isResolved": True,
        "question": "Will the senate confirm the nominee before the recess ends?",
        "uniqueBettorCount": 40,
        "volume": 2500,
        "createdTime": _ms("2026-10-01"),
        "resolutionTime": _ms("2026-10-20T12:00:00"),
        "url": "https://manifold.markets/example",
    }
    market.update(extra)
    return market


def test_due_date_is_seven_days_before_resolution_and_not_before_creation():
    created = _ms("2026-10-01")
    resolved = _ms("2026-10-20T15:00:00")
    assert forecast_due_date(created, resolved) == "2026-10-13"
    late_open = _ms("2026-10-18")
    assert forecast_due_date(late_open, resolved) == "2026-10-18"
    assert forecast_due_date(resolved, resolved) is None


def test_filters_reject_personal_unresolved_non_binary_and_thin_markets():
    start, end = date(2026, 10, 1), date(2026, 12, 11)
    assert reject_reason(_market(), start, end, 30, 1000) is None
    assert (
        reject_reason(_market(question="Will I finish the project by Friday?"), start, end, 30, 1000)
        == "personal_or_meta"
    )
    assert reject_reason(_market(resolution="MKT"), start, end, 30, 1000) == "not_yes_no"
    assert reject_reason(_market(outcomeType="MULTIPLE_CHOICE"), start, end, 30, 1000) == "not_binary"
    assert reject_reason(_market(uniqueBettorCount=3), start, end, 30, 1000) == "few_bettors"
    assert reject_reason(_market(question="Will this market resolve YES?"), start, end, 30, 1000) == "personal_or_meta"
    same_day = _market(createdTime=_ms("2026-10-20"), resolutionTime=_ms("2026-10-20T18:00:00"))
    assert reject_reason(same_day, start, end, 30, 1000) == "no_forecast_day"
    stale = _market(question="Will an AI medal at the olympiad by the end of 2025?")
    assert reject_reason(stale, start, end, 30, 1000) == "stale_horizon"
    homework = _market(question="Will Calvin Wang submit the discussion post homework on time?")
    assert reject_reason(homework, start, end, 30, 1000) == "personal_or_meta"
    early_no = _market(
        question="Will the conjecture be solved by the end of 2027?",
        resolution="NO",
        resolutionTime=_ms("2026-11-20T12:00:00"),
    )
    assert reject_reason(early_no, start, end, 30, 1000) == "early_close"
    still_open = horizon_reject_reason(
        "Will the senate vote on October 15, 2026?",
        date(2026, 10, 8),
        date(2026, 10, 16),
        "YES",
    )
    assert still_open is None


def test_sampling_is_deterministic_and_near_duplicates_collapse_to_the_larger_market():
    assert choose_ids(["b", "a", "c"], 2, seed=7) == choose_ids(["c", "b", "a"], 2, seed=7)
    picked = choose_ids(["a", "b", "c", "d"], 2, seed=7)
    assert len(picked) == 2 and set(picked) <= {"a", "b", "c", "d"}
    rows = [
        {
            "id": "small",
            "question": "Will the senate confirm the nominee before the recess ends?",
            "unique_bettors": 10,
            "volume": 100,
        },
        {
            "id": "large",
            "question": "Will the senate confirm the nominee before the recess ends?",
            "unique_bettors": 80,
            "volume": 100,
        },
        {
            "id": "other",
            "question": "Will the reserve bank cut its policy rate at the December meeting?",
            "unique_bettors": 50,
            "volume": 100,
        },
    ]
    kept = collapse_near_duplicates(rows, threshold=0.69)
    assert {row["id"] for row in kept} == {"large", "other"}


def test_select_and_row_conversion_use_yes_as_one_and_the_strict_floor():
    start, end = date(2026, 10, 1), date(2026, 12, 11)
    popular = [
        _market(
            id=f"pop{index}",
            uniqueBettorCount=40,
            volume=3000,
            question=f"Will z{index}zzzz archive q{index}qqqq show a yes in case file k{index}kkkk?",
        )
        for index in range(15)
    ]
    thin = [
        _market(
            id=f"thin{index}",
            uniqueBettorCount=16,
            volume=250,
            question=f"Will m{index}mmmm ledger r{index}rrrr record a yes for docket n{index}nnnn?",
        )
        for index in range(5)
    ]
    # Fifteen popular markets miss a minimum of 20, so the gate loosens until the thin ones enter.
    selected, info = select_markets(
        popular + thin, start, end, max_items=100, seed=3, protected_questions=[], minimum=20
    )
    assert info["min_bettors"] == 15
    assert len(selected) == 20
    strict, strict_info = select_markets(
        popular, start, end, max_items=100, seed=3, protected_questions=[], minimum=10
    )
    assert strict_info["min_bettors"] == 30
    assert len(strict) == 15
    row = to_row(selected[0], "Resolves YES if the vote succeeds.")
    assert row["split"] == "fresh"
    assert row["label"] == 1
    assert row["evidence"] == []
    assert row["forecast_due_date"] == "2026-10-13"
    assert row["resolution_date"] == "2026-10-20"
    document = {
        "type": "doc",
        "content": [{"type": "paragraph", "content": [{"type": "text", "text": "Resolves YES."}]}],
    }
    assert "Resolves YES." in plain_text(document)


def test_fresh_criteria_excludes_post_forecast_creator_updates():
    start, end = date(2026, 10, 1), date(2026, 12, 11)
    picked, _ = select_markets([_market()], start, end, 1, 3, [], minimum=1)
    row = to_row(
        picked[0],
        "Resolves YES if the confirmation vote succeeds by October 20, 2026.\n"
        "Update 2026-10-11 (PST): Voice votes count.\n"
        "Clarification (Oct 14, 2026): The nomination failed, so I will resolve NO.",
    )
    assert row["resolution_criteria"] == (
        "Resolves YES if the confirmation vote succeeds by October 20, 2026. "
        "Update 2026-10-11 (PST): Voice votes count."
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
