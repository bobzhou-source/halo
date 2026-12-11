"""CPU tests for the offline forecasting search archive."""

import json

import pytest

from forecasting.search_env import (
    ARTICLE_CHARS,
    MAX_TOOL_TURNS,
    MAX_TOP_K,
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
        "url": "https://example.test/a",
    }


def _ids(hits: list[dict]) -> list[str]:
    return [hit["doc_id"] for hit in hits]


def test_bm25_ranks_a_rare_term_first_and_drops_zero_scores():
    docs = [
        _doc("C1", "Notes", "common filler alpha"),
        _doc("C2", "Notes", "common filler beta"),
        _doc("C3", "Notes", "common filler gamma"),
        _doc("RARE", "Notes", "unicorn filler delta"),
        _doc("NONE", "Notes", "unrelated words only"),
    ]
    archive = SearchArchive(docs)
    first = archive.search("common unicorn", top_k=5)
    assert first == archive.search("common unicorn", top_k=5)
    assert _ids(first) == ["RARE", "C1", "C2", "C3"]
    assert set(first[0]) == {"doc_id", "title", "published_date", "snippet"}


def test_a_term_shared_by_most_documents_still_matches():
    docs = [
        _doc("D0", "T", "common filler zero"),
        _doc("D1", "T", "common filler one"),
        _doc("D2", "T", "common filler two"),
        _doc("NONE", "T", "unrelated words only"),
    ]
    hits = SearchArchive(docs).search("common", top_k=5)
    assert _ids(hits) == ["D0", "D1", "D2"]


def test_title_weight_breaks_a_body_only_tie():
    archive = SearchArchive(
        [
            _doc("BODY", "zzz", "rare extra extra"),
            _doc("TITLE", "rare", "extra extra extra"),
            _doc("NONE", "misc", "unrelated words only"),
        ]
    )
    assert _ids(archive.search("rare")) == ["TITLE", "BODY"]
    assert run_tool(archive, "search_archive", {"query": "rare"}) == (
        "1. [TITLE] 2026-01-01 | rare\n   extra extra extra\n2. [BODY] 2026-01-01 | zzz\n   rare extra extra"
    )


def test_top_k_clamps_and_parses():
    docs = [_doc(f"D{i}", "Note", f"zeta item {i}") for i in range(6)]
    archive = SearchArchive(docs)
    assert _ids(archive.search("zeta", top_k=0)) == ["D0"]
    assert _ids(archive.search("zeta", top_k=99)) == ["D0", "D1", "D2", "D3", "D4"]
    assert _ids(archive.search("zeta", top_k="2")) == ["D0", "D1"]
    assert _ids(archive.search("zeta", top_k="garbage")) == ["D0", "D1", "D2"]
    assert _ids(archive.search("zeta")) == ["D0", "D1", "D2"]
    assert _ids(archive.search("zeta", top_k=-4)) == ["D0"]
    two = run_tool(archive, "search_archive", '{"query": "zeta", "top_k": "2"}')
    assert two.startswith("1. [D0]")
    assert "2. [D1]" in two
    assert "3. [D2]" not in two
    garbage = run_tool(archive, "search_archive", {"query": "zeta", "top_k": "nope"})
    assert "3. [D2]" in garbage
    assert "4. [D3]" not in garbage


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
    assert run_tool(archive, "search_archive", {"query": "whether the"}) == (
        'No archived article matched "whether the".'
    )
    assert _ids(archive.search("council")) == ["D"]


def test_open_normalizes_lines_and_keeps_a_short_article():
    raw = "Hello   world \n\nNext\tline"
    archive = SearchArchive([_doc("D", "Title text", raw, "2026-09-12")])
    article = archive.open("D")
    assert article is not None
    assert set(article) == {"doc_id", "title", "published_date", "text"}
    assert article["text"] == "Hello world\n\nNext line"
    assert run_tool(archive, "open_article", {"doc_id": "D"}) == (
        "[D] Title text\nPublished: 2026-09-12\n\nHello world\n\nNext line"
    )


def test_open_normalizes_before_it_clips():
    raw = ("b" * 80) + (" " * (ARTICLE_CHARS + 40))
    clipped = SearchArchive([_doc("D", "T", raw)]).open("D")["text"]
    assert clipped == "b" * 80
    assert _MARKER not in clipped


def test_open_prefers_a_paragraph_break_in_the_last_quarter():
    assert ARTICLE_CHARS == 4800
    left = "A" * 3600
    text = left + "\n" + ("word " * 30) + "End. " + ("z" * 1500)
    assert len(text) > ARTICLE_CHARS
    window = text[:ARTICLE_CHARS]
    assert window.rfind("\n") == 3600
    assert window.rfind(". ") > 3600
    clipped = SearchArchive([_doc("D", "Title", text)]).open("D")["text"]
    assert clipped == left + _MARKER
    assert ARTICLE_CHARS + len(_MARKER) >= len(clipped)
    assert "End" not in clipped
    assert "word" not in clipped


def test_open_uses_a_sentence_end_when_the_paragraph_break_is_earlier():
    prefix = ("B" * 3599) + "\n"
    mid = "c" * 600
    text = prefix + mid + ". " + ("d" * 2000)
    assert text[3599] == "\n"
    assert text[4200:4202] == ". "
    assert len(text) > ARTICLE_CHARS
    clipped = SearchArchive([_doc("D", "Title", text)]).open("D")["text"]
    assert clipped == prefix + mid + "." + _MARKER
    body = clipped[: -len(_MARKER)]
    assert "d" not in body
    assert body.endswith(".")
    assert body[3599] == "\n"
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
    clipped = archive.open("D")["text"]
    assert clipped == ("b" * ARTICLE_CHARS) + _MARKER
    assert len(clipped) == ARTICLE_CHARS + len(_MARKER)
    message = run_tool(archive, "open_article", {"doc_id": "D"})
    assert message.startswith("[D] T\nPublished: 2026-01-01\n\n")
    assert message.endswith(_MARKER)


def test_run_tool_accepts_dict_and_json_text_identically():
    archive = SearchArchive([_doc("D3", "Title text", "The council met. Ships arrived today.", "2026-09-12")])
    payload = {"query": "ships", "top_k": 3}
    as_dict = run_tool(archive, "search_archive", payload)
    as_text = run_tool(archive, "search_archive", json.dumps(payload))
    assert as_dict == as_text
    assert as_dict == "1. [D3] 2026-09-12 | Title text\n   Ships arrived today."
    opened = "[D3] Title text\nPublished: 2026-09-12\n\nThe council met. Ships arrived today."
    assert run_tool(archive, "open_article", {"doc_id": "D3"}) == opened
    assert run_tool(archive, "open_article", json.dumps({"doc_id": "D3"})) == opened
    assert run_tool(archive, "open_article", '{"doc_id": " [D3] "}') == opened
    assert run_tool(archive, "search_archive", {"query": "ships", "limit": 9}).startswith("1. [D3]")
    assert run_tool(archive, "search_archive", {"query": "zzzz"}) == 'No archived article matched "zzzz".'
    assert archive.open(" [D3] ")["doc_id"] == "D3"


def test_run_tool_returns_an_error_line_for_a_bad_call():
    archive = SearchArchive([_doc("D3", "Title text", "Ships arrived today.", "2026-09-12")])
    cases = {
        "malformed": run_tool(archive, "search_archive", "{"),
        "blank": run_tool(archive, "open_article", ""),
        "list-json": run_tool(archive, "search_archive", "[1, 2]"),
        "null": run_tool(archive, "search_archive", "null"),
        "string": run_tool(archive, "search_archive", '"hello"'),
        "python-list": run_tool(archive, "search_archive", [1, 2]),
        "missing": run_tool(archive, "search_archive", {}),
        "none": run_tool(archive, "search_archive", None),
        "empty": run_tool(archive, "search_archive", {"query": "   "}),
        "type": run_tool(archive, "search_archive", {"query": 5}),
        "type-json": run_tool(archive, "search_archive", '{"query": 1}'),
        "unknown": run_tool(archive, "web_search", {"query": "ships"}),
        "missing-id": run_tool(archive, "open_article", {}),
        "empty-id": run_tool(archive, "open_article", {"doc_id": "  "}),
        "type-id": run_tool(archive, "open_article", {"doc_id": 3}),
    }
    for message in cases.values():
        assert message.startswith("Error:")
        assert "\n" not in message
    assert cases["malformed"] == "Error: malformed JSON arguments."
    assert cases["blank"] == "Error: malformed JSON arguments."
    assert cases["list-json"] == "Error: arguments are not a JSON object."
    assert cases["null"] == "Error: arguments are not a JSON object."
    assert cases["string"] == "Error: arguments are not a JSON object."
    assert cases["python-list"] == "Error: arguments are not a JSON object."
    assert cases["missing"] == 'Error: missing required argument "query".'
    assert cases["none"] == 'Error: missing required argument "query".'
    assert cases["empty"] == 'Error: empty required argument "query".'
    assert cases["type"] == 'Error: argument "query" must be a string.'
    assert cases["type-json"] == 'Error: argument "query" must be a string.'
    assert cases["unknown"] == 'Error: unknown tool "web_search".'
    assert cases["missing-id"] == 'Error: missing required argument "doc_id".'
    assert cases["empty-id"] == 'Error: empty required argument "doc_id".'
    assert cases["type-id"] == 'Error: argument "doc_id" must be a string.'


def test_unknown_doc_id_names_the_normalized_id():
    archive = SearchArchive([_doc("D3", "Title text", "Ships arrived.", "2026-09-12")])
    expected = 'Unknown doc_id "NOPE". Use a doc_id returned by search_archive.'
    assert run_tool(archive, "open_article", {"doc_id": "NOPE"}) == expected
    assert run_tool(archive, "open_article", {"doc_id": " [NOPE] "}) == expected
    assert run_tool(archive, "open_article", {"doc_id": "d3"}) == (
        'Unknown doc_id "d3". Use a doc_id returned by search_archive.'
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
    assert MAX_TOOL_TURNS == 4
    assert SNIPPET_CHARS == 200
    assert ARTICLE_CHARS == 4800
    assert MAX_TOP_K == 5
    assert [item["type"] for item in TOOLS] == ["function", "function"]
    by_name = {item["function"]["name"]: item["function"] for item in TOOLS}
    assert list(by_name) == ["search_archive", "open_article"]
    search = by_name["search_archive"]
    opened = by_name["open_article"]
    assert search["description"] == (
        "Searches this question's archive of news articles published before the forecast date; "
        "returns doc ids, titles, dates and short snippets."
    )
    assert search["description"].count(".") == 1
    assert search["parameters"]["type"] == "object"
    assert search["parameters"]["additionalProperties"] is False
    assert search["parameters"]["required"] == ["query"]
    assert set(search["parameters"]["properties"]) == {"query", "top_k"}
    query = search["parameters"]["properties"]["query"]
    top_k = search["parameters"]["properties"]["top_k"]
    assert query["type"] == "string"
    assert query["description"].count(".") == 1
    assert top_k["type"] == "integer"
    assert top_k["default"] == 3
    assert top_k["minimum"] == 1
    assert top_k["maximum"] == 5
    assert top_k["description"].count(".") == 1
    assert "top_k" not in search["parameters"]["required"]
    assert opened["description"] == ("Returns the text of one archived article (clipped to about 1,200 tokens).")
    assert opened["description"].count(".") == 1
    assert opened["parameters"]["type"] == "object"
    assert opened["parameters"]["additionalProperties"] is False
    assert opened["parameters"]["required"] == ["doc_id"]
    assert set(opened["parameters"]["properties"]) == {"doc_id"}
    doc_id = opened["parameters"]["properties"]["doc_id"]
    assert doc_id["type"] == "string"
    assert doc_id["description"].count(".") == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
