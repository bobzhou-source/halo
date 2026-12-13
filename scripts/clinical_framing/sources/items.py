"""The clinical-framing item contract: text hygiene, validation and deterministic JSONL bytes."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

# Characters str.splitlines() breaks on that json.dumps(ensure_ascii=False) leaves raw; they only occur inside JSON
# strings, so escaping them leaves every value unchanged.
UNICODE_LINE_BREAKS = {"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


@dataclass(frozen=True)
class JsonlFormat:
    """How an item file writes a line: the ``json.dumps`` separators, and whether ``UNICODE_LINE_BREAKS`` are
    escaped."""

    separators: tuple[str, str]
    escape_line_breaks: bool


# The PubMed-derived item files are compact with escaped line breaks; the GitHub-derived ones keep json.dumps's
# defaults.
PUBMED_FORMAT = JsonlFormat((",", ":"), escape_line_breaks=True)
GITHUB_FORMAT = JsonlFormat((", ", ": "), escape_line_breaks=False)


def clean_text(text: str) -> str:
    """``text`` with CRLF and CR turned into LF and outer whitespace stripped; the content stays verbatim."""
    return str(text).replace("\r\n", "\n").replace("\r", "\n").strip()


def stable_rank(key: str) -> int:
    """A seed-free integer drawn from ``key``: the deterministic sort and coin of item selection."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)


def word_count(text: str) -> int:
    return len(text.split())


def _dump_line(item: dict[str, Any], fmt: JsonlFormat) -> str:
    line = json.dumps(item, ensure_ascii=False, separators=fmt.separators)
    if fmt.escape_line_breaks:
        for char, escaped in UNICODE_LINE_BREAKS.items():
            line = line.replace(char, escaped)
    return line


def serialize_items(items: Iterable[dict[str, Any]], fmt: JsonlFormat) -> bytes:
    """UTF-8 JSONL of ``items`` sorted by ``item_id``, one ``json.dumps(ensure_ascii=False)`` line each in ``fmt``.

    Raises ``ValueError`` on a duplicate ``item_id``, contexts and gold with different keys, or an empty question or
    context.
    """
    items = sorted(items, key=lambda it: it["item_id"])
    ids = [it["item_id"] for it in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item_id: every item needs a unique id")
    for it in items:
        if set(it["contexts"]) != set(it["gold"]):
            raise ValueError(f"{it['item_id']}: contexts and gold name different conditions")
        if not it["question"] or not all(it["contexts"].values()):
            raise ValueError(f"{it['item_id']}: empty question or context")
    return ("\n".join(_dump_line(it, fmt) for it in items) + "\n").encode("utf-8")
