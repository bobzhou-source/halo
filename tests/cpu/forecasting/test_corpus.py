from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

import pytest

from forecasting import corpus

_DUE = date(2026, 9, 24)
_RETRIEVED = date(2026, 12, 11)
_PARAGRAPHS = [
    f"Paragraph {index} reports that the council discussed the transit budget at length with residents and staff."
    for index in range(8)
]
_EMPTY_PAGE = {"title": "", "published": [], "modified": [], "blocks": []}


def _blocks(*extra: str) -> list[corpus.Block]:
    return [(text, 0.0, False) for text in (*_PARAGRAPHS, *extra)]


def _page(*, published: str = "2026-09-01", modified: str | None = None, extra: tuple[str, ...] = ()) -> dict:
    return {
        "title": "Council weighs transit budget",
        "published": [published],
        "modified": [modified] if modified else [],
        "blocks": _blocks(*extra),
    }


def _doc(doc_id: str, **overrides: Any) -> dict:
    doc = {
        "doc_id": doc_id,
        "title": "Council weighs transit budget",
        "url": f"https://news.example.com/{doc_id.lower()}",
        "published_date": "2026-09-01",
        "modified_date": None,
        "date_sources": {"search": "2026-09-01"},
        "source": "tavily",
        "text_source": "page",
        "text": "\n".join(_PARAGRAPHS),
    }
    return {**doc, **overrides}


def _row(question_id: str, docs: list[dict], *, due: str = "2026-09-24", resolved: str = "2026-10-01") -> dict:
    return {"id": question_id, "forecast_due_date": due, "resolution_date": resolved, "docs": docs}


class _Client:
    def __init__(self, tavily: list[dict], news: list[dict], pages: dict[str, dict], scrapes: dict[str, dict]):
        self._tavily = {"results": tavily}
        self._news = {"data": {"news": news}}
        self._pages = pages
        self._scrapes = scrapes
        self.scraped: list[str] = []

    def tavily(self, body):
        return self._tavily

    def firecrawl_search(self, body):
        return self._news

    def firecrawl_scrape(self, url):
        self.scraped.append(url)
        return self._scrapes.get(url)

    def page(self, url):
        return self._pages.get(url, _EMPTY_PAGE)

    def r2_payload(self, row):
        return None


@pytest.mark.parametrize(
    ("url", "late"),
    [
        ("https://news.example.com/2026/09/24/vote", True),
        ("https://news.example.com/2026/09/23/vote", False),
        ("https://news.example.com/20260930-vote", True),
        ("https://news.example.com/10-01-2026/vote", True),
        ("https://news.example.com/2026/10/vote", True),
        ("https://news.example.com/archive/2027/vote", True),
        ("https://news.example.com/archive/2026/vote", False),
    ],
)
def test_url_dates_on_or_after_the_due_date_are_late(url, late):
    assert corpus.url_is_late(url, _DUE) is late


def test_compose_text_drops_late_blocks_and_refuses_late_updates():
    body, reason = corpus.compose_text(
        _blocks("The council will vote again on October 3, 2026, officials said."), _DUE
    )
    assert reason == "ok"
    assert "October" not in body
    assert body.startswith(_PARAGRAPHS[0])

    _, reason = corpus.compose_text(_blocks("Updated September 30, 2026 with the final vote count."), _DUE)
    assert reason == "late_update"

    late = [f"On October {day}, 2026 the council met again to review the transit budget." for day in range(1, 9)]
    _, reason = corpus.compose_text(_blocks(*late), _DUE)
    assert reason == "late_share"

    _, reason = corpus.compose_text(_blocks()[:2], _DUE)
    assert reason == "thin"


@pytest.mark.parametrize(
    ("candidate", "page", "reason"),
    [
        ({"date": "2026-09-01"}, _page(), "ok"),
        ({"date": "2026-09-24"}, _page(), "late_published"),
        ({"date": "2026-09-01"}, _page(published="2026-09-30"), "late_published"),
        ({"date": "2026-09-01", "url": "https://news.example.com/2026/09/25/vote"}, _page(), "late_published"),
        ({"date": "2026-09-01"}, _page(modified="2026-10-02"), "late_modified"),
        ({"date": "2026-09-01", "title": "Transit budget vote set for 2027"}, _page(), "late_label"),
        ({"date": None}, {**_page(), "published": []}, "undated"),
    ],
)
def test_assess_refuses_any_date_on_or_after_the_due_date(candidate, page, reason):
    base = {"url": "https://news.example.com/vote", "title": "Council weighs transit budget", "source": "tavily"}
    doc, found = corpus.assess({**base, **candidate}, page, _DUE)
    assert found == reason
    assert (doc is not None) is (reason == "ok")
    if doc is not None:
        assert doc["published_date"] < _DUE.isoformat()
        assert corpus.audit_row(_row("q", [{**doc, "doc_id": "D1"}])) == []


def test_build_question_keeps_only_clean_docs_in_search_rank_order():
    clean = "\n".join(_PARAGRAPHS)
    tavily = [
        {"url": "https://a.example.com/one", "title": "Transit plan advances", "published_date": "2026-09-10"},
        {"url": "https://manifold.markets/q/transit", "title": "Will the plan pass?", "published_date": "2026-09-10"},
        {"url": "https://b.example.com/2026/10/01/two", "title": "Plan passes", "published_date": "2026-09-10"},
        {"url": "https://c.example.com/three", "title": "Budget hearing", "published_date": "2026-09-12"},
        {"url": "https://e.example.com/thin", "title": "Thin page", "published_date": "2026-09-13"},
    ]
    news = [
        {"url": "https://d.example.com/four", "title": "Council splits on budget", "date": "Sep 15, 2026"},
        {"url": "https://a.example.com/one/", "title": "Transit plan advances", "date": "Sep 10, 2026"},
    ]
    pages = {
        "https://a.example.com/one": _page(published="2026-09-10"),
        "https://c.example.com/three": _page(published="2026-09-12", modified="2026-09-30"),
        "https://d.example.com/four": _page(published="2026-09-15", extra=("Next vote: October 3, 2026.",)),
        "https://e.example.com/thin": {**_EMPTY_PAGE, "published": ["2026-09-13"]},
    }
    scrapes = {"https://e.example.com/thin": {"data": {"markdown": clean, "metadata": {"title": "Thin page"}}}}
    client = _Client(tavily, news, pages, scrapes)
    row = {"id": "q", "question": "Will the transit plan pass?", "forecast_due_date": "2026-09-24"}
    row["market_url"] = "https://manifold.markets/q/transit"
    with ThreadPoolExecutor(2) as pool:
        docs, stats = corpus.build_question(row, client, pool, eval_split=True, retrieved_on=_RETRIEVED)

    assert [doc["url"] for doc in docs] == [
        "https://a.example.com/one",
        "https://d.example.com/four",
        "https://e.example.com/thin",
    ]
    assert [doc["doc_id"] for doc in docs] == ["D1", "D2", "D3"]
    assert "October" not in docs[1]["text"]
    assert docs[2]["text_source"] == "scrape"
    assert client.scraped == ["https://e.example.com/thin"]
    assert stats["tavily:excluded"] == 1
    assert stats["tavily:late_published"] == 1
    assert stats["tavily:late_modified"] == 1
    corpus.assert_no_leak([_row("q", docs)])


def test_audit_row_names_every_leak():
    docs = [
        _doc("D1"),
        _doc("D2", url="https://news.example.com/2026/10/vote"),
        _doc("D3", title="What to expect in October 2026"),
        _doc("D4", text="The council met on October 3, 2026 to vote."),
        _doc("D5", modified_date="2026-09-24"),
        _doc("D6", date_sources={"meta": "2026-09-25"}),
    ]
    problems = corpus.audit_row(_row("q", docs))
    assert [problem.split(":")[0] for problem in problems] == ["q/D2", "q/D3", "q/D4", "q/D5", "q/D6"]
    with pytest.raises(ValueError, match="5 archive leak"):
        corpus.assert_no_leak([_row("q", docs)])
    corpus.assert_no_leak([_row("q", docs[:1])])


def test_audit_archives_refuses_late_train_questions_and_shared_questions():
    fresh = [_row("f1", [_doc(f"D{index}") for index in range(1, 6)]), _row("f2", [_doc("D1")])]
    early = [
        _doc(f"D{index}", published_date="2025-05-01", date_sources={"search": "2025-05-01"}) for index in range(1, 6)
    ]
    train = [_row("t1", early, due="2025-06-01", resolved="2025-07-01")]
    report = corpus.audit_archives({"fresh": fresh, "train": train})
    assert report["fresh"]["coverage"] == 0.5
    assert report["train"]["with_min_docs"] == 1

    late = [_row("t2", early, due="2026-08-01", resolved="2026-09-24")]
    with pytest.raises(ValueError, match="resolve on or after"):
        corpus.audit_archives({"fresh": fresh, "train": late})
    with pytest.raises(ValueError, match="in both"):
        corpus.audit_archives({"fresh": fresh, "train": [{**train[0], "id": "f1"}]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
