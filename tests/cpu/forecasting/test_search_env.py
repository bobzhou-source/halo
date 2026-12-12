"""CPU tests for the offline forecasting search archive."""

import json

import pytest

from forecasting.search_env import (
    ARTICLE_CHARS,
    SNIPPET_CHARS,
    TOOLS,
    SearchArchive,
    run_tool,
)

_MARKER = "\n[\u2026 clipped]"


def _doc(doc_id: str, title: str, text: str, published: str = "2026-01-01") -> dict:
    return {
        "doc_id": doc_id,
        "title": title,
        "published_date": published,
        "text": text,
        "url": f"https://example.test/{doc_id}",
    }


def _ids(hits: list[dict]) -> list[str]:
    return [hit["doc_id"] for hit in hits]


def test_bm25_ranks_a_rare_term_first_and_drops_zero_scores():
    docs = [
        _doc("C1", "Notes A", "common filler alpha"),
        _doc("C2", "Notes B", "common filler beta"),
        _doc("C3", "Notes C", "common filler gamma"),
        _doc("RARE", "Notes D", "unicorn filler delta"),
        _doc("NONE", "Notes E", "unrelated words only"),
    ]
    archive = SearchArchive(docs)
    first = archive.search("common unicorn", max_results=5)
    assert first == archive.search("common unicorn", max_results=5)
    assert _ids(first) == ["RARE", "C1", "C2", "C3"]
    assert set(first[0]) == {"doc_id", "title", "published_date", "snippet", "url"}


def test_a_term_shared_by_most_documents_still_matches():
    docs = [
        _doc("D0", "T0", "common filler zero"),
        _doc("D1", "T1", "common filler one"),
        _doc("D2", "T2", "common filler two"),
        _doc("NONE", "T3", "unrelated words only"),
    ]
    hits = SearchArchive(docs).search("common")
    assert _ids(hits) == ["D0", "D1", "D2"]


def test_title_weight_breaks_a_body_only_tie():
    archive = SearchArchive(
        [
            {**_doc("BODY", "zzz", "rare extra extra"), "url": ""},
            _doc("TITLE", "rare", "extra extra extra"),
            _doc("NONE", "misc", "unrelated words only"),
        ]
    )
    assert _ids(archive.search("rare")) == ["TITLE", "BODY"]
    assert run_tool(archive, "web_search", {"query": "rare"}) == (
        "[TITLE] 2026-01-01 | rare — extra extra extra\n"
        "   https://example.test/TITLE\n"
        "[BODY] 2026-01-01 | zzz — rare extra extra"
    )


@pytest.mark.parametrize(("arguments", "count"), [({}, 5), ({"max_results": 0}, 1), ({"max_results": 99}, 8)])
def test_max_results_defaults_and_clamps(arguments, count):
    archive = SearchArchive([_doc(f"D{i}", f"Note {i}", f"zeta item {i}") for i in range(10)])
    output = run_tool(archive, "web_search", {"query": "zeta", **arguments})
    assert [line.split("]", 1)[0] for line in output.splitlines() if line.startswith("[")] == [
        f"[D{i}" for i in range(count)
    ]


def test_snippet_starts_at_the_sentence_with_the_most_distinct_terms():
    text = "Nothing relevant happens in this opening sentence. Alpha beta gamma gather in the matching sentence. " + (
        "padding " * 80
    )
    snippet = SearchArchive([_doc("D", "Notes", text)]).search("alpha beta gamma")[0]["snippet"]
    assert snippet.startswith("Alpha beta gamma gather")
    assert snippet.endswith("\u2026")
    assert len(snippet) <= SNIPPET_CHARS + 1
    body = snippet[:-1]
    assert len(body) <= SNIPPET_CHARS
    assert not body.endswith(" ")
    tail = " ".join(text.split())
    tail = tail[tail.index("Alpha beta gamma gather") :]
    assert tail.startswith(body)
    assert tail[len(body)] == " "


def test_repeated_query_token_does_not_beat_two_distinct_terms():
    text = "Alpha alpha alpha lives here. Alpha beta share the ending."
    snippet = SearchArchive([_doc("D", "Notes", text)]).search("alpha beta")[0]["snippet"]
    assert snippet.startswith("Alpha beta share the ending.")


def test_snippet_tie_keeps_the_earliest_sentence():
    text = "Alpha is mentioned early. Later alpha shows up again."
    snippet = SearchArchive([_doc("D", "Notes", text)]).search("alpha")[0]["snippet"]
    assert snippet.startswith("Alpha is mentioned early.")
    assert "Later alpha" in snippet
    assert not snippet.endswith("\u2026")


def test_snippet_starts_at_the_beginning_when_the_body_lacks_the_query():
    text = "No overlap exists in the body. Second sentence follows."
    hits = SearchArchive([_doc("D", "zebra", text)]).search("zebra")
    assert len(hits) == 1
    assert hits[0]["snippet"].startswith("No overlap exists")
    assert not hits[0]["snippet"].lower().startswith("zebra")


def test_snippet_collapses_whitespace():
    text = "Prelude here.\n\nShips   arrived\ttoday after the vote."
    snippet = SearchArchive([_doc("D", "T", text)]).search("ships")[0]["snippet"]
    assert snippet == "Ships arrived today after the vote."


def test_stopwords_are_not_query_terms():
    archive = SearchArchive([_doc("D", "Council", "Whether the council met is unclear.")])
    assert archive.search("whether the") == []
    assert run_tool(archive, "web_search", {"query": "whether the"}) == 'No page matched "whether the".'
    assert _ids(archive.search("council")) == ["D"]


def test_open_normalizes_lines_and_keeps_a_short_article():
    raw = "Hello   world \n\nNext\tline"
    archive = SearchArchive([_doc("D", "Title text", raw, "2026-09-12")])
    article = archive.open("D")
    assert article is not None
    assert set(article) == {"doc_id", "title", "published_date", "text"}
    assert article["text"] == "Hello world\n\nNext line"
    assert run_tool(archive, "fetch_page", {"doc_id": "D"}) == (
        "[D] Title text\nPublished: 2026-09-12\n\nHello world\n\nNext line"
    )


def test_open_normalizes_before_it_clips():
    raw = ("b" * 80) + (" " * (ARTICLE_CHARS + 40))
    clipped = SearchArchive([_doc("D", "T", raw)]).open("D")["text"]
    assert clipped == "b" * 80
    assert _MARKER not in clipped


def test_open_prefers_a_paragraph_break_in_the_last_quarter():
    left = "A" * (ARTICLE_CHARS * 3 // 4)
    text = left + "\n" + ("word " * 30) + "End. " + ("z" * 1500)
    assert len(text) > ARTICLE_CHARS
    window = text[:ARTICLE_CHARS]
    assert window.rfind("\n") == len(left)
    assert window.rfind(". ") > len(left)
    clipped = SearchArchive([_doc("D", "Title", text)]).open("D")["text"]
    assert clipped == left + _MARKER
    assert ARTICLE_CHARS + len(_MARKER) >= len(clipped)
    assert "End" not in clipped
    assert "word" not in clipped


def test_open_uses_a_sentence_end_when_the_paragraph_break_is_earlier():
    prefix = ("B" * (ARTICLE_CHARS * 3 // 4 - 1)) + "\n"
    mid = "c" * (ARTICLE_CHARS // 8)
    text = prefix + mid + ". " + ("d" * 2000)
    assert len(text) > ARTICLE_CHARS
    clipped = SearchArchive([_doc("D", "Title", text)]).open("D")["text"]
    assert clipped == prefix + mid + "." + _MARKER
    body = clipped[: -len(_MARKER)]
    assert "d" not in body
    assert body.endswith(".")
    assert body[len(prefix) - 1] == "\n"
    assert ARTICLE_CHARS + len(_MARKER) >= len(clipped)


def test_open_cuts_at_the_last_space_without_a_sentence_or_paragraph():
    text = "word " * 1000
    window = " ".join(text.split())[:ARTICLE_CHARS]
    assert "\n" not in window
    assert ". " not in window
    assert window.endswith(" ")
    clipped = SearchArchive([_doc("D", "Title", text)]).open("D")["text"]
    assert clipped == window[: window.rfind(" ")] + _MARKER
    assert clipped.endswith("word" + _MARKER)
    assert ARTICLE_CHARS + len(_MARKER) >= len(clipped)


def test_open_hard_cuts_when_the_window_has_no_break():
    text = "b" * (ARTICLE_CHARS + 80)
    archive = SearchArchive([_doc("D", "T", text)])
    message = run_tool(archive, "fetch_page", {"doc_id": "D"})
    assert message == f"[D] T\nPublished: 2026-01-01\n\n{'b' * ARTICLE_CHARS}{_MARKER}"


def test_run_tool_accepts_dict_and_json_text_identically():
    archive = SearchArchive([_doc("D3", "Title text", "The council met. Ships arrived today.", "2026-09-12")])
    payload = {"query": "ships", "max_results": 3}
    as_dict = run_tool(archive, "web_search", payload)
    as_text = run_tool(archive, "web_search", json.dumps(payload))
    assert as_dict == as_text == "[D3] 2026-09-12 | Title text — Ships arrived today.\n   https://example.test/D3"
    opened = "[D3] Title text\nPublished: 2026-09-12\n\nThe council met. Ships arrived today."
    assert run_tool(archive, "fetch_page", {"doc_id": "D3"}) == opened
    assert run_tool(archive, "fetch_page", '{"doc_id": " [D3] "}') == opened


@pytest.mark.parametrize(
    ("tool", "arguments", "error"),
    [
        ("web_search", "{", "malformed JSON"),
        ("fetch_page", "", "malformed JSON"),
        ("web_search", "[1, 2]", "arguments are not a JSON object"),
        ("web_search", "null", "arguments are not a JSON object"),
        ("web_search", [1, 2], "arguments are not a JSON object"),
        ("web_search", {}, 'missing required argument "query"'),
        ("web_search", None, 'missing required argument "query"'),
        ("web_search", {"query": "   "}, 'empty required argument "query"'),
        ("web_search", '{"query": 1}', 'argument "query" must be a string'),
        ("unknown", {"query": "ships"}, 'unknown tool "unknown"'),
        ("fetch_page", {}, 'missing required argument "doc_id"'),
        ("fetch_page", {"doc_id": "  "}, 'empty required argument "doc_id"'),
        ("fetch_page", {"doc_id": 3}, 'argument "doc_id" must be a string'),
        ("web_search", {"query": "ships", "sort": "oldest"}, 'argument "sort"'),
        ("web_search", {"query": "ships", "days_back": 0}, 'argument "days_back"'),
        ("web_search", {"query": "ships", "days_back": -1}, 'argument "days_back"'),
        ("web_search", {"query": "ships", "days_back": True}, 'argument "days_back"'),
        ("web_search", {"query": "ships", "days_back": "2"}, 'argument "days_back"'),
    ],
)
def test_run_tool_returns_an_error_line_for_a_bad_call(tool, arguments, error):
    archive = SearchArchive([_doc("D3", "Title text", "Ships arrived today.")], before="2026-02-01")
    message = run_tool(archive, tool, arguments)
    assert message.startswith(f"Error: {error}")
    assert "\n" not in message


def test_unknown_doc_id_names_the_normalized_id():
    archive = SearchArchive([_doc("D3", "Title text", "Ships arrived.", "2026-09-12")])
    expected = 'Unknown doc_id "NOPE". Use a doc_id returned by web_search.'
    assert run_tool(archive, "fetch_page", {"doc_id": "NOPE"}) == expected
    assert run_tool(archive, "fetch_page", {"doc_id": " [NOPE] "}) == expected
    assert run_tool(archive, "fetch_page", {"doc_id": "d3"}) == (
        'Unknown doc_id "d3". Use a doc_id returned by web_search.'
    )
    assert archive.open("d3") is None
    assert archive.open("NOPE") is None


def test_constructor_rejects_duplicates_and_missing_fields():
    base = _doc("A", "Title", "body")
    with pytest.raises(ValueError, match="duplicate"):
        SearchArchive([base, dict(base)])
    for field in ("doc_id", "title", "published_date", "text"):
        broken = dict(base)
        del broken[field]
        with pytest.raises(ValueError, match=f"missing {field}"):
            SearchArchive([broken])


def test_tools_schema_matches_the_two_functions():
    assert [item["type"] for item in TOOLS] == ["function", "function"]
    assert [item["function"]["name"] for item in TOOLS] == ["web_search", "fetch_page"]
    expected = {
        "web_search": {
            "query": {"type": "string"},
            "sort": {"type": "string", "enum": ["relevance", "date"], "default": "relevance"},
            "days_back": {"type": ["integer", "null"], "default": None, "minimum": 1},
            "max_results": {"type": "integer", "default": 5, "minimum": 1, "maximum": 8},
        },
        "fetch_page": {"doc_id": {"type": "string"}},
    }
    for tool, required in zip(TOOLS, ("query", "doc_id"), strict=True):
        function = tool["function"]
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        assert parameters["required"] == [required]
        assert parameters["additionalProperties"] is False
        assert {
            name: {key: value for key, value in spec.items() if key != "description"}
            for name, spec in parameters["properties"].items()
        } == expected[function["name"]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
