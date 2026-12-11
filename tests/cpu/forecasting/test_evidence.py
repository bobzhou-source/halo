"""The evidence gate keeps only dates strictly before the forecast due date."""

import json
from datetime import date

import pytest

from forecasting import data, evidence
from forecasting.evidence import build_search_body, mentions_date_after, parse_published, select_evidence

DUE = "2025-02-05"


def _payload(news: list[dict]) -> dict:
    return {"success": True, "creditsUsed": 2, "data": {"news": news}}


def _item(title: str, url: str, published: str, snippet: str) -> dict:
    return {"title": title, "url": url, "date": published, "snippet": snippet}


def test_search_range_ends_the_day_before_the_due_date():
    body = build_search_body("Will it rain on the following Monday?", "2024-03-01")
    assert "cd_max:2/29/2024" in body["tbs"]
    assert "cd_min:1/1/2019" in body["tbs"]
    assert body["sources"] == ["news"]
    march = build_search_body("Will the vote happen?", "2025-03-01")
    assert "cd_max:2/28/2025" in march["tbs"]


def test_gate_drops_late_missing_and_unparseable_dates_and_future_mentions():
    kept, stats = select_evidence(
        _payload(
            [
                _item("Early", "https://example.com/early", "Nov 6, 2024", "The hearing was scheduled."),
                _item("Due day", "https://example.com/due", "Feb 5, 2025", "Published on the due date."),
                _item("Late", "https://example.com/late", "Mar 1, 2025", "This ran after the due date."),
                _item("Missing", "https://example.com/missing", "", "No date here."),
                _item("Relative", "https://example.com/rel", "1 month ago", "Recent copy."),
                _item("Leak", "https://example.com/leak", "Jan 2, 2025", "On March 2, 2025 the vote passed."),
                _item("Junk", "https://example.com/junk", "sometime recently", "No calendar date."),
            ]
        ),
        DUE,
        date(2026, 12, 11),
    )
    assert [item["url"] for item in kept] == ["https://example.com/early"]
    assert kept[0]["published"] == "2024-11-06"
    assert stats["dropped_date"] >= 5
    assert stats["dropped_leak"] == 1
    assert mentions_date_after("On March 2, 2025 the vote passed.", date(2025, 2, 5))
    assert mentions_date_after("On March 2 2025 the vote passed.", date(2025, 2, 5))
    assert mentions_date_after("Filed 3/2/2025 in the district.", date(2025, 2, 5))
    assert not mentions_date_after("Filed 1/2/2025 in the district.", date(2025, 2, 5))
    assert not mentions_date_after("The hearing was in November 2024.", date(2025, 2, 5))


def test_a_relative_date_before_the_due_date_is_kept():
    published = parse_published("2 days ago", date(2025, 2, 1))
    assert published == date(2025, 1, 30)
    kept, _stats = select_evidence(
        _payload([_item("Recent", "https://example.com/recent", "2 days ago", "Still before the due date.")]),
        DUE,
        date(2025, 2, 1),
    )
    assert kept[0]["published"] == "2025-01-30"


def test_at_most_three_verified_results_are_kept_and_snippets_are_clipped():
    news = [
        _item(f"Title {index}", f"https://example.com/{index}", "Jan 1, 2025", "word " * 300) for index in range(6)
    ]
    kept, stats = select_evidence(_payload(news), DUE, date(2026, 12, 11))
    assert len(kept) == 3
    assert stats["kept"] == 3
    assert all(len(item["snippet"]) <= 600 for item in kept)


def test_date_screen_catches_late_article_path_and_full_snippet_before_clipping():
    kept, stats = select_evidence(
        _payload(
            [
                _item("A", "https://example.com/2025/3/02/update", "Jan 1, 2025", "Headline preview."),
                _item("B", "https://example.com/b", "Jan 1, 2025", "word " * 200 + "On March 2, 2025 it passed."),
                _item("C", "https://example.com/2025/01/01/preview", "2025-01-01T10:00:00Z", "What to watch."),
            ]
        ),
        DUE,
        date(2026, 12, 11),
    )
    assert [item["title"] for item in kept] == ["C"]
    assert stats["dropped_leak"] == 2


def test_evidence_freezes_eval_then_keeps_recent_train_at_snapshot(tmp_path, monkeypatch):
    for key, value in {
        "SPLITS_DIR": tmp_path,
        "CACHE_DIR": tmp_path / "cache",
        "AUDIT_PATH": tmp_path / "audit.json",
        "TELEMETRY_PATH": tmp_path / "telemetry.json",
        "LEDGER_PATH": tmp_path / "credits.json",
        "READY_PATH": tmp_path / "READY_evidence",
        "EVAL_READY_PATH": tmp_path / "READY_eval_evidence",
    }.items():
        monkeypatch.setattr(evidence, key, value)
    monkeypatch.setattr(data, "SPLITS_DIR", tmp_path)
    monkeypatch.setattr(evidence, "SEARCHES_PER_MINUTE", 1)
    monkeypatch.setattr(evidence, "remaining_credits", lambda _session: 7000)
    monkeypatch.setattr(evidence, "_worker_session", lambda _key: None)

    def row(name, due):
        return {"id": name, "question": name, "forecast_due_date": due, "label": 1, "evidence": []}

    for split in evidence.EVAL_SPLITS:
        data.write_jsonl(tmp_path / f"{split}.jsonl", [row(split, DUE)])
    data.write_jsonl(
        tmp_path / "train.jsonl",
        [row("older", "2025-01-25"), row("latest", "2025-01-31")],
    )
    searched = []

    def search(_session, body, _deadline):
        question = body["query"]
        if question == "older":
            raise evidence._SnapshotReached
        if question == "latest":
            assert evidence.EVAL_READY_PATH.is_file()
        searched.append(question)
        return _payload([_item("News", f"https://example.com/{question}", "Jan 1, 2025", "The vote is scheduled.")])

    monkeypatch.setattr(evidence, "_post_search", search)
    telemetry = evidence._enrich_locked("unused", evidence.SPLIT_PRIORITY, 7000, True, float("inf"))
    assert searched == ["test", "fresh", "dev", "latest"]
    assert telemetry["credits_used"] == evidence.PROBE_CREDITS + 8
    assert telemetry["coverage"]["train"] == {"attempted": 1, "rows": 2, "with_evidence": 1}
    final = data.load_jsonl(tmp_path / "train_rl.jsonl")
    assert [(row["id"], bool(row["evidence"])) for row in final] == [("older", False), ("latest", True)]
    assert json.loads(evidence.READY_PATH.read_text())["snapshot_deadline_reached"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
