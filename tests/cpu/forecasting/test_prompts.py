"""Prompt text carries the forecast date, the answer format, and the evidence."""

import pytest

from forecasting.prompts import REASONING_EFFORT, build_messages


def _row(**extra) -> dict:
    row = {
        "id": "item",
        "label": 1,
        "forecast_due_date": "2025-01-28",
        "split": "dev",
        "question": "Will the senate confirm the nominee before March?",
        "background": "The hearing is already scheduled.",
        "resolution_criteria": "Resolves YES if a confirmation vote succeeds.",
        "evidence": [],
    }
    row.update(extra)
    return row


def test_messages_name_the_date_the_format_and_the_evidence():
    assert REASONING_EFFORT == "medium"
    messages = build_messages(
        _row(
            evidence=[
                {
                    "title": "Hearing set",
                    "url": "https://example.com/hearing",
                    "published": "2025-01-20",
                    "snippet": "The committee scheduled a vote.",
                }
            ]
        )
    )
    assert [message["role"] for message in messages] == ["system", "user"]
    user = messages[1]["content"]
    system = messages[0]["content"]
    assert "Today is 2025-01-28" in user
    assert "Information after this date must not be assumed." in user
    assert "<answer>P</answer>" in user
    assert "decimal probability in [0, 1]" in user
    assert "https://example.com/hearing" in user
    assert "2025-01-20" in user
    assert "The hearing is already scheduled." in user
    assert "hindsight" in system or "after that date" in system


def test_missing_evidence_is_stated():
    user = build_messages(_row())[1]["content"]
    assert "No dated evidence was retrieved." in user
    assert "https://" not in user


def test_evidence_published_on_the_forecast_date_is_refused():
    with pytest.raises(ValueError, match="published on or after"):
        build_messages(_row(evidence=[{"published": "2025-01-28", "title": "The vote passed"}]))


def test_long_evidence_stays_inside_the_character_budget():
    snippet = "word " * 500
    messages = build_messages(
        _row(
            evidence=[
                {"title": "A", "url": "https://example.com/a", "published": "2025-01-01", "snippet": snippet},
                {"title": "B", "url": "https://example.com/b", "published": "2025-01-02", "snippet": snippet},
                {"title": "C", "url": "https://example.com/c", "published": "2025-01-03", "snippet": snippet},
            ]
        )
    )
    assert len(messages[1]["content"]) <= 4000
    assert "https://example.com/a" in messages[1]["content"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
