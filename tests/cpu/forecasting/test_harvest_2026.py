"""Harvest filters, due dates, chronological splits, and balanced sampling."""

from datetime import UTC, date, datetime

import pytest

from forecasting.harvest_2026 import (
    cap_groups,
    drop_fresh_overlap,
    due_and_horizon,
    kalshi_candidate,
    manifold_candidate,
    polymarket_candidate,
    protected_index,
    select_balanced,
    select_natural,
    split_pools,
    text_reject_reason,
)


def _ms(day: str) -> int:
    stamp = datetime.fromisoformat(day).replace(tzinfo=UTC)
    return int(stamp.timestamp() * 1000)


def _poly(**extra) -> dict:
    market = {
        "id": "101",
        "closed": True,
        "umaResolutionStatus": "resolved",
        "question": "Will the senate confirm the nominee before the recess ends?",
        "description": "Resolves YES if the confirmation vote succeeds.",
        "outcomes": '["Yes", "No"]',
        "outcomePrices": '["1", "0"]',
        "volumeNum": 25000,
        "createdAt": "2026-01-02T00:00:00Z",
        "closedTime": "2026-03-20 18:00:00+00",
        "slug": "senate-confirm-nominee",
        "events": [{"id": "55", "slug": "senate-confirm-nominee", "title": "Senate confirmation"}],
    }
    market.update(extra)
    return market


def _kalshi(**extra) -> dict:
    market = {
        "ticker": "KXFED-26MAR-T4",
        "event_ticker": "KXFED-26MAR",
        "market_type": "binary",
        "result": "yes",
        "title": "Will the federal funds rate upper bound exceed the stated strike after March?",
        "yes_sub_title": "Above 4%",
        "rules_primary": "Resolves Yes if the published upper bound is above 4 percent.",
        "volume_fp": "1500.00",
        "open_time": "2026-01-05T00:00:00Z",
        "close_time": "2026-03-18T18:00:00Z",
        "settlement_ts": "2026-03-18T18:05:00Z",
    }
    market.update(extra)
    return market


def _manifold(**extra) -> dict:
    market = {
        "id": "m1",
        "outcomeType": "BINARY",
        "resolution": "NO",
        "isResolved": True,
        "question": "Will the reserve bank cut its policy rate at the March meeting?",
        "uniqueBettorCount": 40,
        "volume": 2500,
        "createdTime": _ms("2026-01-10"),
        "resolutionTime": _ms("2026-03-20T12:00:00"),
        "url": "https://manifold.markets/example",
        "textDescription": "Resolves YES if the bank cuts the policy rate.",
    }
    market.update(extra)
    return market


def _row(row_id: str, resolved: str, label: int, source: str = "polymarket", sports: bool = False) -> dict:
    return {
        "id": row_id,
        "question": f"Will event {row_id} happen before the stated deadline?",
        "resolution_date": resolved,
        "forecast_due_date": "2026-03-01",
        "label": label,
        "source": source,
        "volume": 1000,
        "unique_bettors": 0,
        "group": row_id,
        "sports": sports,
    }


def test_clean_binary_markets_keep_labels_and_due_dates():
    poly, reason = polymarket_candidate(_poly())
    assert reason is None and poly is not None
    assert poly["label"] == 1
    assert poly["id"] == "polymarket-101"
    assert poly["forecast_due_date"] == "2026-03-13"
    assert poly["resolution_date"] == "2026-03-20"
    kalshi, reason = kalshi_candidate(_kalshi())
    assert reason is None and kalshi is not None
    assert kalshi["label"] == 1
    assert kalshi["question"].endswith("(Above 4%)")
    manifold, reason = manifold_candidate(_manifold())
    assert reason is None and manifold is not None
    assert manifold["label"] == 0
    assert manifold["forecast_due_date"] == "2026-03-13"


def test_filters_drop_partial_noise_short_and_early_due_dates():
    assert polymarket_candidate(_poly(outcomePrices='["0.5", "0.5"]'))[1] == "not_yes_no"
    assert polymarket_candidate(_poly(outcomes='["Over", "Under"]', outcomePrices='["1", "0"]'))[1] == "not_yes_no"
    assert polymarket_candidate(_poly(question="Will BTC price be above 100000 on Friday?"))[1] == "noise"
    assert polymarket_candidate(_poly(question="Will it rain?"))[1] == "too_short"
    assert kalshi_candidate(_kalshi(result="scalar"))[1] == "not_yes_no"
    assert kalshi_candidate(_kalshi(title="Gold price up in next 15 mins?", yes_sub_title=""))[1] == "noise"
    due, reason = due_and_horizon(
        "Will the senate confirm the nominee before the recess ends?",
        _ms("2026-01-02"),
        _ms("2026-01-16T12:00:00"),
        "YES",
    )
    assert due is None and reason == "due_before_floor"
    stale = text_reject_reason("Will an AI medal at the olympiad by the end of 2025?", "")
    assert stale is None
    due, reason = due_and_horizon(
        "Will an AI medal at the olympiad by the end of 2025?",
        _ms("2026-01-02"),
        _ms("2026-03-20T12:00:00"),
        "NO",
    )
    assert reason == "stale_horizon"


def test_group_cap_near_duplicates_and_fresh_overlap():
    rows = [
        {
            **_row("a", "2026-03-01", 1),
            "group": "evt",
            "volume": 10,
            "question": "Will the senate confirm the nominee before the recess ends?",
        },
        {
            **_row("b", "2026-03-01", 0),
            "group": "evt",
            "volume": 50,
            "question": "Will the house confirm the nominee before the recess ends?",
        },
        {
            **_row("c", "2026-03-01", 1),
            "group": "evt",
            "volume": 40,
            "question": "Will the court confirm the nominee before the recess ends?",
        },
        {
            **_row("d", "2026-03-02", 1),
            "group": "other",
            "volume": 5,
            "question": "Will the reserve bank cut its policy rate at the March meeting?",
        },
    ]
    kept = cap_groups(rows, limit=2)
    assert {row["id"] for row in kept} == {"b", "c", "d"}
    protected = protected_index(["Will the reserve bank cut its policy rate at the March meeting?"])
    disjoint = drop_fresh_overlap(kept, protected)
    assert {row["id"] for row in disjoint} == {"b", "c"}


def test_splits_are_chronological_and_train_is_balanced():
    rows = [_row(f"t{i}", "2026-04-01", i % 2, source="polymarket" if i < 8 else "kalshi") for i in range(12)]
    rows += [_row(f"d{i}", "2026-09-10", i % 2, source="manifold") for i in range(6)]
    train, dev = split_pools(rows)
    assert max(row["resolution_date"] for row in train) < min(row["resolution_date"] for row in dev)
    picked = select_balanced(train, 8, seed=3)
    assert len(picked) == 8
    assert 0.48 <= sum(row["label"] for row in picked) / len(picked) <= 0.52
    assert select_balanced(train, 8, seed=3) == picked
    natural = select_natural(dev, 4, seed=4)
    assert len(natural) == 4
    assert date.fromisoformat(max(row["resolution_date"] for row in natural)) < date(2026, 10, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
