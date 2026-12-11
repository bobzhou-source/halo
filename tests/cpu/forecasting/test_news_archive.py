"""CPU tests for the CC-NEWS archive, its builder, and the hybrid search over it."""

import itertools
import random
import time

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
            ("https://a.test/1", "Zorblat election called", "2026-02-27", "The zorblat vote is called for March."),
            ("https://a.test/2", "Zorblat result announced", "2026-03-01", "Zorblat winner announced on the due day."),
            ("https://a.test/3", "Zorblat recount finished", "2026-03-05", "The zorblat recount ended after the due."),
            ("https://b.test/4", "Weather outlook", "2026-02-01", "Rain and zorblat-free skies."),
            ("https://shared.test/x", "Shared story", "2026-02-10", "A zorblat story both sources carry."),
        ],
    )


def test_search_and_open_never_return_an_article_crawled_on_or_after_the_due_date(news):
    hits = news.search(["zorblat"], _DUE, 10)
    assert hits and all(hit["published_date"] < _DUE for hit in hits)
    assert "Zorblat result announced" not in {hit["title"] for hit in hits}
    assert news.open(2, _DUE) is None and news.open(3, _DUE) is None
    assert news.open(1, _DUE)["title"] == "Zorblat election called"
    archive = search_env.SearchArchive([], news, _DUE)
    output = search_env.run_tool(archive, "search_archive", {"query": "zorblat result recount", "top_k": 5})
    assert "announced" not in output and "recount finished" not in output
    assert search_env.run_tool(archive, "open_article", {"doc_id": "N2"}).startswith("Unknown doc_id")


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
    hits = archive.search("zorblat", top_k=5)
    ids = [hit["doc_id"] for hit in hits]
    assert ids[0].startswith("D") and ids[1].startswith("N")
    assert len({hit["title"] for hit in hits}) == len(hits) == 4
    assert archive.open("D2")["title"] == "Zorblat poll"
    assert archive.open("N1")["title"] == "Zorblat election called"
    assert archive.open("N999") is None and archive.open("Nx") is None


def test_an_archive_without_a_due_date_refuses_news(news):
    with pytest.raises(ValueError, match="due date"):
        search_env.SearchArchive([], news)


def test_a_query_on_a_large_archive_takes_under_15_ms(tmp_path):
    rng = random.Random(0)
    words = [f"w{index}" for index in range(20_000)]
    zipf = list(itertools.accumulate(1.0 / rank for rank in range(1, len(words) + 1)))
    articles = []
    for index in range(30_000):
        day = f"2025-{1 + index % 12:02d}-{1 + index % 28:02d}"
        body = " ".join(rng.choices(words, cum_weights=zipf, k=150))
        articles.append((f"https://n.test/{index}", " ".join(rng.choices(words, cum_weights=zipf, k=8)), day, body))
    news = _write_archive(tmp_path / "big.sqlite", articles)
    archive = search_env.SearchArchive([], news, "2025-07-01")
    queries = [" ".join(rng.choices(words, cum_weights=zipf, k=8)) for _ in range(50)]
    archive.search(queries[0])
    started = time.perf_counter()
    for query in queries:
        archive.search(query, top_k=5)
    assert (time.perf_counter() - started) / len(queries) < 0.015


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
            ("https://r.test/2", "Quoll news", "2026-02-01", "quoll " * 60),
            ("https://r.test/3", "Quoll update", "2026-02-15", "quoll " * 60),
        ]
        + [(f"https://r.test/f{i}", f"Filler {i}", "2026-01-05", "filler words " * 40) for i in range(30)],
    )
    hits = news.search(["quoll", "quokka"], _DUE, 3)
    assert [hit["title"] for hit in hits] == ["Quoll quokka summit", "Quoll update", "Quoll news"]
    assert [hit["matched"] for hit in hits] == [2, 1, 1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
