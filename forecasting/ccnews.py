"""Build the shared CC-NEWS archive (:mod:`forecasting.news_archive`) from Atlantic-CC CC-NEWS parquet months.

``shard`` filters one month to clean English news with a title and indexes it; ``candidates`` takes each question's
best matches crawled before its due date from one shard; ``assemble`` writes those candidates plus a uniform sample
of distractors into one deduplicated archive. An article's date is its WARC crawl day, which no later edit moves.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pyarrow.parquet as pq

from forecasting import news_archive, search_env
from forecasting.corpus import EXCLUDED_DOMAINS, keyword_query
from forecasting.data import SPLITS_DIR, load_jsonl, write_jsonl

logger = logging.getLogger(__name__)

DATASET_ID = "commoncrawl/atlantic-cc-v1.0"
FIRST_MONTH = "2024-06"
LAST_MONTH = "2026-10"
MIN_FASTTEXT = 0.70
MIN_BODY_CHARS = 250
STORED_CHARS = search_env.ARTICLE_CHARS
# Odds and exchange sites, and sites that post machine-written stock-ticker notes by the thousand.
NEWS_EXCLUDED_DOMAINS = EXCLUDED_DOMAINS | {
    "oddsshark.com",
    "covers.com",
    "sportsbettingdime.com",
    "mexc.com",
    "mexc.co",
    "themarketsdaily.com",
    "tickerreport.com",
    "etfdailynews.com",
    "wkrb13.com",
    "americanbankingnews.com",
    "com-unik.info",
    "theenterpriseleader.com",
    "thelincolnianonline.com",
    "zolmax.com",
    "dailypolitical.com",
    "thecerbatgem.com",
    "modernreaders.com",
    "transcriptdaily.com",
    "marketbeat.com",
}
# Per question: the best matches in each month, and the best kept across months.
TOP_PER_SHARD = 20
TOP_KEPT = 40
DISTRACTORS = 250_000
_CRAWL_DAY = re.compile(r"CC-NEWS-(\d{4})(\d{2})(\d{2})\d{6}-")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)[ \t]*")
_MD_LINK = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")
_TITLE_KEY = re.compile(r"[^a-z0-9]+")
_BATCH_ROWS = 20_000


def crawl_day(warc_path: str) -> str:
    """The ISO crawl day a CC-NEWS WARC file name carries. Raises ValueError on any other path."""
    match = _CRAWL_DAY.search(warc_path)
    if match is None:
        raise ValueError(f"no CC-NEWS crawl timestamp in {warc_path!r}")
    return date(*map(int, match.groups())).isoformat()


def host(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def is_excluded(url_host: str) -> bool:
    return any(url_host == domain or url_host.endswith(f".{domain}") for domain in NEWS_EXCLUDED_DOMAINS)


def title_key(title: str) -> str:
    return _TITLE_KEY.sub(" ", title.lower()).strip()


def split_article(text: str) -> tuple[str, str] | None:
    """The ``# Title`` line and the body of a Resiliparse markdown page, images dropped and links reduced to their
    text, the body clipped to :data:`STORED_CHARS`; ``None`` without a title or with a body under
    :data:`MIN_BODY_CHARS`."""
    if not text.startswith("# "):
        return None
    head, _, body = text.partition("\n")
    title = " ".join(head[2:].split())
    body = _MD_LINK.sub(r"\1", _MD_IMAGE.sub("", body)).strip()
    if not title or len(body) < MIN_BODY_CHARS:
        return None
    return title, body[:STORED_CHARS]


def month_files(raw_dir: Path, month: str) -> list[Path]:
    files = sorted((raw_dir / "data-parquet" / f"crawl=CC-NEWS-{month}").glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no CC-NEWS parquet parts for {month} under {raw_dir}")
    return files


def months(first: str = FIRST_MONTH, last: str = LAST_MONTH) -> list[str]:
    year, month = map(int, first.split("-"))
    out = []
    while f"{year:04d}-{month:02d}" <= last:
        out.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def create_archive(path: Path) -> sqlite3.Connection:
    """A new archive file in the :mod:`forecasting.news_archive` schema, tuned for one bulk load."""
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode = OFF")
    connection.execute("PRAGMA synchronous = OFF")
    for statement in news_archive.SCHEMA:
        connection.execute(statement)
    return connection


def finish_archive(connection: sqlite3.Connection) -> None:
    """Index the text and the crawl day, count each term's articles, merge the FTS segments, and compact the file."""
    connection.execute("INSERT INTO docs_fts(docs_fts) VALUES ('rebuild')")
    connection.execute(news_archive.CRAWL_DATE_INDEX)
    connection.execute("INSERT INTO docs_fts(docs_fts) VALUES ('optimize')")
    add_terms_table(connection)
    connection.commit()
    connection.execute("ANALYZE")
    connection.execute("VACUUM")
    connection.close()


def add_terms_table(connection: sqlite3.Connection) -> None:
    for statement in news_archive.TERMS_TABLE:
        connection.execute(statement)


def _month_articles(files: list[Path], stats: Counter[str]) -> Iterator[tuple[str, str, str, str, str]]:
    columns = ["url", "warc_path", "text", "fasttext_score"]
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=_BATCH_ROWS, columns=columns):
            for url, warc_path, text, score in zip(*(batch.column(name).to_pylist() for name in columns), strict=True):
                stats["rows"] += 1
                if score is None or score < MIN_FASTTEXT:
                    stats["low_fasttext"] += 1
                    continue
                url_host = host(url)
                if is_excluded(url_host):
                    stats["excluded_domain"] += 1
                    continue
                parts = split_article(text or "")
                if parts is None:
                    stats["no_title_or_short"] += 1
                    continue
                yield url, url_host, parts[0], crawl_day(warc_path), parts[1]


def build_shard(raw_dir: Path, month: str, out: Path) -> dict[str, Any]:
    """One month's clean articles, first crawl kept per URL and per normalized title, as an archive file."""
    stats: Counter[str] = Counter()
    articles = sorted(_month_articles(month_files(raw_dir, month), stats), key=lambda article: article[3])
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    connection = create_archive(out)
    kept = 0
    for url, url_host, title, day, body in articles:
        key = title_key(title)
        if url in seen_urls or key in seen_titles:
            stats["duplicate"] += 1
            continue
        seen_urls.add(url)
        seen_titles.add(key)
        connection.execute(
            "INSERT INTO docs (url, host, title, crawl_date, text) VALUES (?, ?, ?, ?, ?)",
            (url, url_host, title, day, body),
        )
        kept += 1
    finish_archive(connection)
    return {"month": month, "kept": kept, **stats}


def question_queries(paths: list[Path]) -> list[dict[str, str]]:
    """Each question's id, split (its file's stem), due day and keyword query, the input of ``candidates``."""
    return [
        {
            "id": row["id"],
            "split": path.stem,
            "due": str(row["forecast_due_date"]),
            "query": keyword_query(str(row["question"])),
        }
        for path in paths
        for row in load_jsonl(path)
    ]


def shard_candidates(shard: Path, queries: list[dict[str, str]], month: str) -> list[dict[str, Any]]:
    """Each question's :data:`TOP_PER_SHARD` best matches in the shard of ``month`` crawled before its due date,
    with the number of query terms each holds."""
    archive = news_archive.NewsArchive(shard)
    out = []
    for query in queries:
        if query["due"] <= f"{month}-01":
            continue
        hits = archive.search(
            news_archive.query_terms(query["query"], search_env.STOPWORDS), query["due"], TOP_PER_SHARD
        )
        out.extend(
            {
                "id": query["id"],
                "month": month,
                "doc": int(hit["doc_id"].removeprefix(news_archive.NEWS_ID_PREFIX)),
                "day": hit["published_date"],
                "matched": hit["matched"],
            }
            for hit in hits
        )
    return out


def select_candidates(candidates: list[dict[str, Any]]) -> set[tuple[str, int]]:
    """(month, doc) pairs kept: per question the :data:`TOP_KEPT` holding the most query terms, newest first, the
    order the archive's search returns them in."""
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        by_question[candidate["id"]].append(candidate)
    kept: set[tuple[str, int]] = set()
    for hits in by_question.values():
        best = sorted(hits, key=lambda hit: (hit["matched"], hit["day"]), reverse=True)[:TOP_KEPT]
        kept.update((hit["month"], hit["doc"]) for hit in best)
    return kept


def _shard_rows(shard: Path, ids: list[int]) -> Iterator[tuple[str, str, str, str, str]]:
    connection = sqlite3.connect(f"file:{shard}?mode=ro&immutable=1", uri=True)
    for start in range(0, len(ids), 900):
        chunk = ids[start : start + 900]
        yield from connection.execute(
            f"SELECT url, host, title, crawl_date, text FROM docs WHERE id IN ({','.join('?' * len(chunk))})", chunk
        )
    connection.close()


def assemble(shard_dir: Path, kept: set[tuple[str, int]], out: Path, distractors: int, seed: int) -> dict[str, Any]:
    """The archive of every kept candidate plus ``distractors`` articles drawn uniformly from all shards, the first
    crawl kept per URL and per normalized title."""
    sizes = {
        path.stem: sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        .execute("SELECT max(id) FROM docs")
        .fetchone()[0]
        for path in sorted(shard_dir.glob("*.sqlite"))
    }
    rng = random.Random(seed)
    population = sum(sizes.values())
    chosen: dict[str, set[int]] = defaultdict(set)
    for month, doc in kept:
        chosen[month].add(doc)
    candidate_count = sum(len(docs) for docs in chosen.values())
    for month, size in sizes.items():
        share = round(distractors * size / population)
        chosen[month].update(rng.sample(range(1, size + 1), min(share, size)))
    connection = create_archive(out)
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    stats: Counter[str] = Counter()
    for month in sorted(sizes):
        for url, url_host, title, day, body in sorted(
            _shard_rows(shard_dir / f"{month}.sqlite", sorted(chosen[month])), key=lambda row: row[3]
        ):
            key = title_key(title)
            if is_excluded(url_host):
                stats["excluded_domain"] += 1
                continue
            if url in seen_urls or key in seen_titles:
                stats["duplicate"] += 1
                continue
            seen_urls.add(url)
            seen_titles.add(key)
            connection.execute(
                "INSERT INTO docs (url, host, title, crawl_date, text) VALUES (?, ?, ?, ?, ?)",
                (url, url_host, title, day, body),
            )
            stats["kept"] += 1
    finish_archive(connection)
    return {"candidates": candidate_count, "shard_population": population, "distractors": distractors, **stats}


def archive_stats(path: Path) -> dict[str, Any]:
    """Article count, crawl-day range, per-month counts, top hosts and file size of an archive."""
    connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    per_month = dict(connection.execute("SELECT substr(crawl_date, 1, 7), count(*) FROM docs GROUP BY 1 ORDER BY 1"))
    first, last, count = connection.execute("SELECT min(crawl_date), max(crawl_date), count(*) FROM docs").fetchone()
    hosts = connection.execute("SELECT host, count(*) FROM docs GROUP BY host ORDER BY 2 DESC LIMIT 20").fetchall()
    connection.close()
    return {
        "articles": count,
        "first_crawl": first,
        "last_crawl": last,
        "bytes": path.stat().st_size,
        "per_month": per_month,
        "top_hosts": hosts,
    }


def hit_rates(path: Path, queries: list[dict[str, str]], sample: dict[str, int], seed: int) -> dict[str, Any]:
    """Per split, over a seeded sample of its questions searched with their keyword query: the share with any
    article, with one holding at least two query terms, and with one crawled in the last 30 days before the due
    date, among the top 5; and the search latency percentiles in milliseconds."""
    archive = news_archive.NewsArchive(path)
    rng = random.Random(seed)
    report: dict[str, Any] = {}
    for split, count in sample.items():
        rows = [query for query in queries if query["split"] == split]
        rows = rng.sample(rows, min(count, len(rows)))
        any_hit = two_terms = recent = 0
        latencies = []
        for query in rows:
            started = time.perf_counter()
            hits = archive.search(news_archive.query_terms(query["query"], search_env.STOPWORDS), query["due"], 5)
            latencies.append((time.perf_counter() - started) * 1000)
            recent_from = (date.fromisoformat(query["due"]) - timedelta(days=30)).isoformat()
            any_hit += bool(hits)
            two_terms += any(hit["matched"] >= 2 for hit in hits)
            recent += any(hit["published_date"] >= recent_from for hit in hits)
        latencies.sort()
        report[split] = {
            "questions": len(rows),
            "any": any_hit / len(rows),
            "two_terms": two_terms / len(rows),
            "last_30_days": recent / len(rows),
            "ms_p50": round(latencies[len(latencies) // 2], 2),
            "ms_p95": round(latencies[int(len(latencies) * 0.95)], 2),
            "ms_max": round(latencies[-1], 2),
        }
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    queries = commands.add_parser("queries", help="write every question's keyword query")
    queries.add_argument("--out", type=Path, required=True)
    queries.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[SPLITS_DIR / f"{name}.jsonl" for name in ("train", "dev", "test", "fresh")],
        help="question files; each file's stem is its split",
    )
    shard = commands.add_parser("shard", help="filter and index one month")
    shard.add_argument("--raw", type=Path, required=True)
    shard.add_argument("--month", required=True)
    shard.add_argument("--out", type=Path, required=True)
    candidates = commands.add_parser("candidates", help="each question's best matches in one month's shard")
    candidates.add_argument("--shard", type=Path, required=True)
    candidates.add_argument("--queries", type=Path, required=True)
    candidates.add_argument("--out", type=Path, required=True)
    build = commands.add_parser("assemble", help="write the archive from the shards and their candidates")
    build.add_argument("--shards", type=Path, required=True)
    build.add_argument("--candidates", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--distractors", type=int, default=DISTRACTORS)
    build.add_argument("--seed", type=int, default=0)
    terms = commands.add_parser("terms", help="add the term counts to an archive written without them")
    terms.add_argument("--db", type=Path, required=True)
    stats = commands.add_parser("stats", help="summarize an archive")
    stats.add_argument("--db", type=Path, required=True)
    hits = commands.add_parser("hitrate", help="retrieval hit rates and latency per split")
    hits.add_argument("--db", type=Path, required=True)
    hits.add_argument("--queries", type=Path, required=True)
    hits.add_argument("--sample", nargs="+", default=["train=1000", "dev=200", "fresh=200"], help="SPLIT=COUNT")
    hits.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    started = time.monotonic()
    if args.command == "queries":
        write_jsonl(args.out, question_queries(args.data))
        return
    if args.command == "shard":
        report = build_shard(args.raw, args.month, args.out)
    elif args.command == "candidates":
        month = args.shard.stem
        found = shard_candidates(args.shard, load_jsonl(args.queries), month)
        write_jsonl(args.out, found)
        report = {"month": month, "candidates": len(found)}
    elif args.command == "assemble":
        found = [row for path in sorted(args.candidates.glob("*.jsonl")) for row in load_jsonl(path)]
        report = assemble(args.shards, select_candidates(found), args.out, args.distractors, args.seed)
        report.update(archive_stats(args.out))
    elif args.command == "terms":
        connection = sqlite3.connect(args.db)
        add_terms_table(connection)
        connection.commit()
        connection.close()
        report = {"db": str(args.db)}
    elif args.command == "hitrate":
        sample = {split: int(count) for split, count in (item.split("=") for item in args.sample)}
        report = hit_rates(args.db, load_jsonl(args.queries), sample, args.seed)
    else:
        report = archive_stats(args.db)
    report["seconds"] = round(time.monotonic() - started, 1)
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
