"""CPU tests for the CC-NEWS archive, its builder, and the hybrid search over it."""

import re
from datetime import date, timedelta
from timeit import repeat

import pytest

from forecasting import ccnews, news_archive, search_env
from forecasting.news_archive import NewsArchive

_DUE = "2026-03-01"


def _write_archive(path, articles):
    connection = ccnews.create_archive(path)
    connection.executemany(
        "INSERT INTO docs (url, host, title, crawl_date, text) VALUES (?, ?, ?, ?, ?)",
        [(url, ccnews.host(url), title, day, text) for url, title, day, text in articles],
    )
    connection.commit()
    ccnews.finish_archive(connection)
    return NewsArchive(path)


@pytest.fixture
def news(tmp_path):
    return _write_archive(
        tmp_path / "news.sqlite",
        [
            ("https://b.test/4", "Weather outlook", "2026-02-01", "Rain and zorblat-free skies."),
            ("https://shared.test/x", "Shared story", "2026-02-10", "A zorblat story both sources carry."),
            ("https://a.test/1", "Zorblat election called", "2026-02-27", "The zorblat vote is called for March."),
            ("https://a.test/2", "Zorblat result announced", "2026-03-01", "Zorblat winner announced on the due day."),
            ("https://a.test/3", "Zorblat recount finished", "2026-03-05", "The zorblat recount ended after the due."),
        ],
    )


@pytest.fixture
def hybrid(news):
    docs = [
        {"doc_id": doc_id, "title": title, "published_date": day, "text": "Zorblat vote news."}
        for doc_id, title, day in [
            ("D1", "First poll", "2026-01-25"),
            ("D2", "Latest poll", "2026-02-28"),
            ("D3", "Election day result", _DUE),
            ("D4", "Recount result", "2026-03-02"),
        ]
    ]
    return search_env.SearchArchive(docs, news, _DUE)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"sort": "relevance"}, ["D1", "N3", "D2", "N2", "N1"]),
        ({"sort": "date"}, ["D2", "N3", "N2", "N1", "D1"]),
        ({"sort": "relevance", "days_back": 2}, ["D2", "N3"]),
        ({"sort": "date", "days_back": 2}, ["D2", "N3"]),
    ],
)
def test_search_tools_respect_the_cutoff_and_recent_window(hybrid, arguments, expected):
    result = search_env.run_tool(hybrid, "web_search", {"query": "zorblat", "max_results": 8, **arguments})
    hits = re.findall(r"^\[(\w+)\] (\d{4}-\d{2}-\d{2}) \|", result, re.MULTILINE)
    assert [doc_id for doc_id, _ in hits] == expected
    assert all(day < _DUE for _, day in hits)


def test_fetch_page_refuses_own_and_news_pages_at_or_after_the_cutoff(hybrid):
    for doc_id in ("D3", "D4", "N4", "N5"):
        assert search_env.run_tool(hybrid, "fetch_page", {"doc_id": doc_id}) == (
            f'Unknown doc_id "{doc_id}". Use a doc_id returned by web_search.'
        )
    assert "Published: 2026-02-28" in search_env.run_tool(hybrid, "fetch_page", {"doc_id": "D2"})
    assert "Published: 2026-02-27" in search_env.run_tool(hybrid, "fetch_page", {"doc_id": "N3"})


def test_query_syntax_in_a_query_is_searched_as_words(news):
    terms = news_archive.query_terms('zorblat" OR NEAR(called) -* AND', search_env.STOPWORDS)
    assert [hit["title"] for hit in news.search(terms, _DUE, 1)] == ["Zorblat election called"]


def test_hybrid_search_interleaves_both_sources_and_drops_a_repeated_story(news):
    own = [
        {
            "doc_id": "D1",
            "title": "Shared story",
            "published_date": "2026-02-10",
            "text": "A zorblat story both sources carry.",
            "url": "https://shared.test/x",
        },
        {"doc_id": "D2", "title": "Zorblat poll", "published_date": "2026-02-20", "text": "Zorblat polls tighten."},
    ]
    archive = search_env.build_archive({"docs": own, "forecast_due_date": _DUE}, news)
    hits = archive.search("zorblat")
    ids = [hit["doc_id"] for hit in hits]
    assert ids[0].startswith("D") and ids[1].startswith("N")
    assert len({hit["title"] for hit in hits}) == len(hits) == 4
    assert archive.open("D2")["title"] == "Zorblat poll"
    assert archive.open("N3")["title"] == "Zorblat election called"
    assert archive.open("N999") is None and archive.open("Nx") is None


def test_an_archive_without_a_due_date_refuses_news(news):
    with pytest.raises(ValueError, match="due date"):
        search_env.SearchArchive([], news)


@pytest.fixture(scope="module")
def large_archive(tmp_path_factory):
    start = date(2026, 1, 1)
    articles = [
        (
            f"https://news.test/{day}/{index}",
            f"Daily bulletin {day}/{index}",
            (start + timedelta(days=day)).isoformat(),
            "Reports about the election. " * 30 + ("zorblat recount " if index % 15 == 0 else "local news"),
        )
        for day in range(60)
        for index in range(60)
    ]
    news = _write_archive(tmp_path_factory.mktemp("large-news") / "news.sqlite", articles)
    return search_env.SearchArchive([], news, _DUE)


@pytest.mark.parametrize(
    ("tool", "arguments", "expected_prefix"),
    [
        ("web_search", {"query": "election zorblat recount", "sort": "relevance"}, "[N"),
        ("web_search", {"query": "election zorblat recount", "sort": "date"}, "[N"),
        ("web_search", {"query": "election zorblat recount", "days_back": 2}, "[N"),
        ("web_search", {"query": "election zorblat recount", "sort": "date", "days_back": 2}, "[N"),
        ("fetch_page", {"doc_id": "N1200"}, "[N1200] Daily bulletin"),
    ],
)
def test_archive_tool_calls_take_under_twenty_ms(large_archive, tool, arguments, expected_prefix):
    def call():
        return search_env.run_tool(large_archive, tool, arguments)

    assert call().startswith(expected_prefix)
    assert min(repeat(call, repeat=5, number=1)) < 0.020


def test_split_article_takes_the_title_line_and_cleans_the_body():
    body = "Body ![logo](x.png) with a [link](https://x) " + "word " * 60
    assert ccnews.split_article(f"#  A   Title \n{body}") == (
        "A Title",
        body.replace("![logo](x.png) ", "").replace("[link](https://x)", "link").strip(),
    )
    assert ccnews.split_article(f"No title\n{body}") is None
    assert ccnews.split_article("# Title\nshort body") is None
    assert len(ccnews.split_article("# T\n" + "x" * 9000)[1]) == ccnews.STORED_CHARS


def test_crawl_day_reads_the_warc_timestamp_and_refuses_other_paths():
    path = "crawl-data/CC-NEWS/2025/01/CC-NEWS-20250115121639-00336.warc.gz"
    assert ccnews.crawl_day(path) == "2025-01-15"
    with pytest.raises(ValueError):
        ccnews.crawl_day("crawl-data/CC-MAIN-2025/x.warc.gz")


def test_market_domains_and_their_subdomains_are_excluded():
    assert ccnews.is_excluded("polymarket.com") and ccnews.is_excluded("news.kalshi.com")
    assert not ccnews.is_excluded("reuters.com") and not ccnews.is_excluded("notpolymarket.com")


def test_selection_keeps_the_most_terms_then_the_newest_per_question():
    hits = [
        {"id": "q", "month": "2026-01", "doc": doc, "day": f"2026-01-{1 + doc % 28:02d}", "matched": 1}
        for doc in range(ccnews.TOP_KEPT)
    ]
    hits += [{"id": "q", "month": "2025-01", "doc": 500, "day": "2025-01-01", "matched": 2}]
    hits += [{"id": "r", "month": "2026-01", "doc": 900, "day": "2026-01-01", "matched": 1}]
    kept = ccnews.select_candidates(hits)
    oldest_single = min(range(ccnews.TOP_KEPT), key=lambda doc: (1 + doc % 28, -doc))
    assert ("2025-01", 500) in kept and ("2026-01", 900) in kept
    assert ("2026-01", oldest_single) not in kept and len(kept) == ccnews.TOP_KEPT + 1


def test_search_prefers_more_rare_terms_then_the_newest(tmp_path):
    news = _write_archive(
        tmp_path / "rank.sqlite",
        [
            ("https://r.test/1", "Quoll quokka summit", "2026-01-01", "quoll quokka " * 30),
            *[(f"https://r.test/f{i}", f"Filler {i}", "2026-01-05", "filler words " * 40) for i in range(30)],
            ("https://r.test/2", "Quoll news", "2026-02-01", "quoll " * 60),
            ("https://r.test/3", "Quoll update", "2026-02-15", "quoll " * 60),
        ],
    )
    hits = news.search(["quoll", "quokka"], _DUE, 3)
    assert [hit["title"] for hit in hits] == ["Quoll quokka summit", "Quoll update", "Quoll news"]
    assert [hit["matched"] for hit in hits] == [2, 1, 1]


def test_news_newest_prefers_day_over_term_count_and_since_is_inclusive(tmp_path):
    news = _write_archive(
        tmp_path / "tiers.sqlite",
        [
            *[(f"https://r.test/f{i}", f"Filler {i}", "2026-01-01", "filler") for i in range(40)],
            ("https://r.test/1", "Outside window", "2026-02-09", "quoll quokka echidna"),
            ("https://r.test/2", "Window start", "2026-02-10", "quoll quokka echidna"),
            ("https://r.test/3", "Newer but fewer terms", "2026-02-15", "quoll quokka"),
            ("https://r.test/4", "Single term", "2026-02-25", "echidna"),
            ("https://r.test/5", "On due date", _DUE, "quoll quokka echidna"),
        ],
    )
    terms = ["quoll", "quokka", "echidna"]
    assert [hit["title"] for hit in news.search(terms, _DUE, 5, since="2026-02-10")] == [
        "Window start",
        "Newer but fewer terms",
        "Single term",
    ]
    assert [hit["title"] for hit in news.search(terms, _DUE, 5, since="2026-02-10", newest=True)] == [
        "Newer but fewer terms",
        "Window start",
    ]
    assert [hit["title"] for hit in news.search(terms, _DUE, 5, since="2026-02-16", newest=True)] == ["Single term"]
    assert news.search(terms, _DUE, 5, since=_DUE) == []


def test_news_rejects_ids_out_of_crawl_day_order(tmp_path):
    with pytest.raises(ValueError, match="does not number its articles in crawl-day order"):
        _write_archive(
            tmp_path / "unordered.sqlite",
            [
                ("https://r.test/1", "Later", "2026-02-02", "news"),
                ("https://r.test/2", "Earlier", "2026-02-01", "news"),
            ],
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
