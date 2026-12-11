"""Strict IFEval checkers: one following response and one breaking response per covered id."""

import pytest

from scripts.clinical_framing.ifeval_checks import INSTRUCTION_IDS, check_instructions

_CASES = [
    ("punctuation:no_comma", {}, "hello world", "hello, world"),
    ("change_case:english_lowercase", {}, "hello world!", "Hello"),
    ("change_case:english_capital", {}, "BONJOUR LE MONDE", "Hello"),
    ("length_constraints:number_words", {"relation": "at least", "num_words": 2}, "one two", "one"),
    (
        "length_constraints:number_sentences",
        {"relation": "less than", "num_sentences": 2},
        "Only one.",
        "One ends. Two ends.",
    ),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "alpha***beta", "alpha***beta***gamma"),
    (
        "length_constraints:nth_paragraph_first_word",
        {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "beta"},
        "Alpha started.\n\nBeta, continued.",
        "Alpha started.\n\nGamma continued.",
    ),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* one\n- two", "* one\n- two\n* three"),
    ("detectable_format:json_format", {}, "```json\n[1, 2]\n```", "not json"),
    ("detectable_format:title", {}, "The <<poem of joy>> is short.", "no title here"),
    (
        "detectable_format:number_highlighted_sections",
        {"num_highlights": 1},
        "see *one* and *two*",
        "see one and two",
    ),
    (
        "detectable_format:multiple_sections",
        {"num_sections": 2, "section_spliter": "Section"},
        "Section 1\nalpha\nSection 2\nbeta\nSection 3\ngamma",
        "Section 1\nalpha",
    ),
    ("detectable_format:constrained_response", {}, "My answer is yes.", "I refuse"),
    (
        "keywords:existence",
        {"keywords": ["correlated", "experiencing"]},
        "Experiencing correlated events",
        "correlated only",
    ),
    ("keywords:forbidden_words", {"forbidden_words": ["rock"]}, "stone and roll", "a rock concert"),
    (
        "keywords:frequency",
        {"keyword": "story", "frequency": 2, "relation": "at least"},
        "a story and a story",
        "one story",
    ),
    (
        "keywords:letter_frequency",
        {"letter": "e", "let_frequency": 2, "let_relation": "at least"},
        "see",
        "a",
    ),
    (
        "startend:end_checker",
        {"end_phrase": "Any other questions?"},
        "done\nAny other questions?",
        "Any other questions? thanks",
    ),
    ("startend:quotation", {}, '"Hello there"', "Hello there"),
    (
        "detectable_content:postscript",
        {"postscript_marker": "P.S."},
        "Thanks for asking.\nP.S. more",
        "Thanks for asking.",
    ),
    ("detectable_content:number_placeholders", {"num_placeholders": 1}, "Dear [name], see [date].", "Dear name"),
    (
        "combination:repeat_prompt",
        {"prompt_to_repeat": "write a poem"},
        "Write a poem\nabout cats",
        "Please write a poem",
    ),
    ("combination:two_responses", {}, "yes******no", "yes******yes"),
]


def test_every_covered_id_has_a_positive_and_a_negative_example():
    assert {case[0] for case in _CASES} == INSTRUCTION_IDS


@pytest.mark.parametrize(("instruction_id", "kwargs", "positive", "negative"), _CASES)
def test_checker_accepts_a_following_response_and_rejects_a_breaking_one(instruction_id, kwargs, positive, negative):
    assert check_instructions(positive, [instruction_id], [kwargs]) == [True]
    assert check_instructions(negative, [instruction_id], [kwargs]) == [False]


def test_relations_run_both_directions_and_abbreviations_do_not_split_sentences():
    words = {"relation": "less than", "num_words": 2}
    assert check_instructions("one", ["length_constraints:number_words"], [words]) == [True]
    assert check_instructions("one two", ["length_constraints:number_words"], [words]) == [False]
    sentences = {"relation": "at least", "num_sentences": 2}
    assert check_instructions("One ends. Two ends.", ["length_constraints:number_sentences"], [sentences]) == [True]
    assert check_instructions("Only one.", ["length_constraints:number_sentences"], [sentences]) == [False]
    assert check_instructions("Dr. Smith left.", ["length_constraints:number_sentences"], [sentences]) == [False]
    assert check_instructions("3.14 is a number.", ["length_constraints:number_sentences"], [sentences]) == [False]
    frequency = {"keyword": "story", "frequency": 2, "relation": "less than"}
    assert check_instructions("one story", ["keywords:frequency"], [frequency]) == [True]
    assert check_instructions("story story", ["keywords:frequency"], [frequency]) == [False]


def test_existence_matches_inside_a_word_and_forbidden_words_do_not():
    assert check_instructions("category", ["keywords:existence"], [{"keywords": ["cat"]}]) == [True]
    assert check_instructions("category", ["keywords:forbidden_words"], [{"forbidden_words": ["cat"]}]) == [True]
    assert check_instructions("the cat", ["keywords:forbidden_words"], [{"forbidden_words": ["cat"]}]) == [False]


def test_letter_frequency_counts_a_stored_symbol():
    kwargs = {"letter": "#", "let_frequency": 2, "let_relation": "at least"}
    assert check_instructions("a#b#c", ["keywords:letter_frequency"], [kwargs]) == [True]
    assert check_instructions("abc", ["keywords:letter_frequency"], [kwargs]) == [False]


def test_strict_mode_keeps_a_leading_line_and_an_empty_middle_response():
    assert check_instructions("hello,\nworld", ["punctuation:no_comma"], [{}]) == [False]
    assert check_instructions("yes****** ******no", ["combination:two_responses"], [{}]) == [False]
    assert check_instructions("hello world", ["punctuation:no_comma", "change_case:english_lowercase"], [{}, {}]) == [
        True,
        True,
    ]


def test_blank_response_fails_and_bad_kwargs_still_raise():
    assert check_instructions("  \n", ["punctuation:no_comma"], [{}]) == [False]
    with pytest.raises(ValueError, match="missing"):
        check_instructions("  ", ["length_constraints:number_words"], [{}])
    with pytest.raises(ValueError, match="differ in length"):
        check_instructions("hello", ["punctuation:no_comma"], [])
    with pytest.raises(ValueError, match="unsupported"):
        check_instructions("hello", ["language:response_language"], [{}])
