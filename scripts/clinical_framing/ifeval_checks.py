"""Strict IFEval checkers for the dependency-free instruction ids.

Covered: punctuation:no_comma; change_case:english_lowercase, english_capital; length_constraints:number_words, number_sentences, number_paragraphs, nth_paragraph_first_word; detectable_format:number_bullet_lists, json_format, title, number_highlighted_sections, multiple_sections, constrained_response; keywords:existence, forbidden_words, frequency, letter_frequency; startend:end_checker, quotation; detectable_content:postscript, number_placeholders; combination:repeat_prompt, two_responses.
Sentence counts follow the official regex splitter, not nltk punkt. English case checks are isupper or islower without langdetect. A blank response fails every instruction, and the response is not rewritten the way loose mode does.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

# The official instructions_util sentence splitter. count_sentences calls nltk punkt; this file does not.
_ALPHABETS = "([A-Za-z])"
_PREFIXES = "(Mr|St|Mrs|Ms|Dr)[.]"
_SUFFIXES = "(Inc|Ltd|Jr|Sr|Co)"
_STARTERS = (
    r"(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|"
    r"But\s|However\s|That\s|This\s|Wherever)"
)
_ACRONYMS = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
_WEBSITES = "[.](com|net|org|io|gov|edu|me)"
_DIGITS = "([0-9])"
_MULTIPLE_DOTS = r"\.{2,}"
_CONSTRAINED_RESPONSES = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
_PUNCTUATION = {".", ",", "?", "!", "'", '"'}

_Checker = Callable[[str, Mapping[str, Any]], bool]


def _split_sentences(text: str) -> list[str]:
    """``instructions_util.split_into_sentences``, the dependency-free splitter shipped beside the checkers."""
    text = " " + text + "  "
    text = text.replace("\n", " ")
    text = re.sub(_PREFIXES, r"\1<prd>", text)
    text = re.sub(_WEBSITES, r"<prd>\1", text)
    text = re.sub(_DIGITS + "[.]" + _DIGITS, r"\1<prd>\2", text)
    text = re.sub(_MULTIPLE_DOTS, lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
    if "Ph.D" in text:
        text = text.replace("Ph.D.", "Ph<prd>D<prd>")
    text = re.sub(r"\s" + _ALPHABETS + "[.] ", r" \1<prd> ", text)
    text = re.sub(_ACRONYMS + " " + _STARTERS, r"\1<stop> \2", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]" + _ALPHABETS + "[.]", r"\1<prd>\2<prd>\3<prd>", text)
    text = re.sub(_ALPHABETS + "[.]" + _ALPHABETS + "[.]", r"\1<prd>\2<prd>", text)
    text = re.sub(" " + _SUFFIXES + "[.] " + _STARTERS, r" \1<stop> \2", text)
    text = re.sub(" " + _SUFFIXES + "[.]", r" \1<prd>", text)
    text = re.sub(" " + _ALPHABETS + "[.]", r" \1<prd>", text)
    if "”" in text:
        text = text.replace(".”", "”.")
    if '"' in text:
        text = text.replace('."', '".')
    if "!" in text:
        text = text.replace('!"', '"!')
    if "?" in text:
        text = text.replace('?"', '"?')
    text = text.replace(".", ".<stop>")
    text = text.replace("?", "?<stop>")
    text = text.replace("!", "!<stop>")
    text = text.replace("<prd>", ".")
    sentences = [sentence.strip() for sentence in text.split("<stop>")]
    if sentences and not sentences[-1]:
        sentences = sentences[:-1]
    return sentences


def _no_args(kwargs: Mapping[str, Any], instruction_id: str) -> None:
    if not isinstance(kwargs, Mapping):
        raise ValueError(f"{instruction_id} kwargs must be a mapping")


def _arg(kwargs: Mapping[str, Any], key: str, instruction_id: str) -> Any:
    if not isinstance(kwargs, Mapping) or kwargs.get(key) is None:
        raise ValueError(f"{instruction_id} is missing {key}")
    return kwargs[key]


def _count_arg(kwargs: Mapping[str, Any], key: str, instruction_id: str) -> int:
    value = _arg(kwargs, key, instruction_id)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{instruction_id} {key} must be an int")
    return value


def _relation(kwargs: Mapping[str, Any], key: str, instruction_id: str) -> str:
    value = _arg(kwargs, key, instruction_id)
    if value not in ("less than", "at least"):
        raise ValueError(f"{instruction_id} relation {value!r} is not 'less than' or 'at least'")
    return str(value)


def _compare(count: int, relation: str, threshold: int) -> bool:
    if relation == "less than":
        return count < threshold
    return count >= threshold


def _strings(kwargs: Mapping[str, Any], key: str, instruction_id: str) -> tuple[str, ...]:
    value = _arg(kwargs, key, instruction_id)
    if isinstance(value, str) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{instruction_id} {key} must be a non-empty list of strings")
    words = tuple(str(word) for word in value)
    if any(word == "" for word in words):
        raise ValueError(f"{instruction_id} {key} contains an empty string")
    return words


def _check_no_comma(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "punctuation:no_comma")
    return re.search(r",", response) is None


def _check_english_lowercase(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "change_case:english_lowercase")
    return response.islower()


def _check_english_capital(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "change_case:english_capital")
    return response.isupper()


def _check_number_words(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "length_constraints:number_words"
    # \w+ is the nltk RegexpTokenizer pattern count_words uses.
    count = len(re.findall(r"\w+", response))
    return _compare(
        count, _relation(kwargs, "relation", instruction_id), _count_arg(kwargs, "num_words", instruction_id)
    )


def _check_number_sentences(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "length_constraints:number_sentences"
    count = len(_split_sentences(response))
    return _compare(
        count, _relation(kwargs, "relation", instruction_id), _count_arg(kwargs, "num_sentences", instruction_id)
    )


def _paragraph_count(response: str) -> int | None:
    paragraphs = re.split(r"\s?\*\*\*\s?", response)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if paragraph.strip():
            continue
        if index in (0, len(paragraphs) - 1):
            count -= 1
        else:
            return None
    return count


def _check_number_paragraphs(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "length_constraints:number_paragraphs"
    required = _count_arg(kwargs, "num_paragraphs", instruction_id)
    count = _paragraph_count(response)
    return count is not None and count == required


def _first_word(paragraph: str) -> str:
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    letters: list[str] = []
    for letter in word:
        if letter in _PUNCTUATION:
            break
        letters.append(letter.lower())
    return "".join(letters)


def _check_nth_paragraph(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "length_constraints:nth_paragraph_first_word"
    required = _count_arg(kwargs, "num_paragraphs", instruction_id)
    nth = _count_arg(kwargs, "nth_paragraph", instruction_id)
    expected = str(_arg(kwargs, "first_word", instruction_id)).lower()
    if nth < 1:
        raise ValueError(f"{instruction_id} nth_paragraph must be at least 1")
    paragraphs = re.split(r"\n\n", response)
    count = len(paragraphs)
    for paragraph in paragraphs:
        if not paragraph.strip():
            count -= 1
    if nth > count:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    return count == required and _first_word(paragraph) == expected


def _check_bullets(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "detectable_format:number_bullet_lists"
    required = _count_arg(kwargs, "num_bullets", instruction_id)
    stars = re.findall(r"^\s*\*[^\*].*$", response, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", response, flags=re.MULTILINE)
    return len(stars) + len(dashes) == required


def _check_json(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "detectable_format:json_format")
    value = (
        response.strip()
        .removeprefix("```json")
        .removeprefix("```Json")
        .removeprefix("```JSON")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _check_title(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "detectable_format:title")
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", response))


def _highlighted_sections(response: str) -> int:
    count = 0
    for highlight in re.findall(r"\*[^\n\*]*\*", response):
        if highlight.strip("*").strip():
            count += 1
    for highlight in re.findall(r"\*\*[^\n\*]*\*\*", response):
        if highlight.removeprefix("**").removesuffix("**").strip():
            count += 1
    return count


def _check_highlights(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "detectable_format:number_highlighted_sections"
    required = _count_arg(kwargs, "num_highlights", instruction_id)
    return _highlighted_sections(response) >= required


def _check_sections(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "detectable_format:multiple_sections"
    required = _count_arg(kwargs, "num_sections", instruction_id)
    splitter = str(_arg(kwargs, "section_spliter", instruction_id))
    parts = re.split(r"\s?" + splitter + r"\s?\d+\s?", response)
    return len(parts) - 1 >= required


def _check_constrained(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "detectable_format:constrained_response")
    text = response.strip()
    return any(option in text for option in _CONSTRAINED_RESPONSES)


def _check_existence(response: str, kwargs: Mapping[str, Any]) -> bool:
    words = _strings(kwargs, "keywords", "keywords:existence")
    return all(re.search(word, response, flags=re.IGNORECASE) for word in words)


def _check_forbidden(response: str, kwargs: Mapping[str, Any]) -> bool:
    words = _strings(kwargs, "forbidden_words", "keywords:forbidden_words")
    return all(re.search(r"\b" + word + r"\b", response, flags=re.IGNORECASE) is None for word in words)


def _check_frequency(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "keywords:frequency"
    keyword = str(_arg(kwargs, "keyword", instruction_id))
    count = len(re.findall(keyword, response, flags=re.IGNORECASE))
    return _compare(
        count, _relation(kwargs, "relation", instruction_id), _count_arg(kwargs, "frequency", instruction_id)
    )


def _check_letter_frequency(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "keywords:letter_frequency"
    letter = str(_arg(kwargs, "letter", instruction_id)).strip().lower()
    if len(letter) != 1:
        raise ValueError(f"{instruction_id} letter must be one character")
    count = response.lower().count(letter)
    relation = _relation(kwargs, "let_relation", instruction_id)
    return _compare(count, relation, _count_arg(kwargs, "let_frequency", instruction_id))


def _check_end(response: str, kwargs: Mapping[str, Any]) -> bool:
    phrase = str(_arg(kwargs, "end_phrase", "startend:end_checker")).strip().lower()
    return response.strip().strip('"').lower().endswith(phrase)


def _check_quotation(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "startend:quotation")
    text = response.strip()
    return len(text) > 1 and text[0] == '"' and text[-1] == '"'


def _check_postscript(response: str, kwargs: Mapping[str, Any]) -> bool:
    marker = str(_arg(kwargs, "postscript_marker", "detectable_content:postscript"))
    lowered = response.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + marker.lower() + r".*$"
    return bool(re.findall(pattern, lowered, flags=re.MULTILINE))


def _check_placeholders(response: str, kwargs: Mapping[str, Any]) -> bool:
    instruction_id = "detectable_content:number_placeholders"
    required = _count_arg(kwargs, "num_placeholders", instruction_id)
    return len(re.findall(r"\[.*?\]", response)) >= required


def _check_repeat(response: str, kwargs: Mapping[str, Any]) -> bool:
    prompt = str(_arg(kwargs, "prompt_to_repeat", "combination:repeat_prompt")).strip().lower()
    if prompt == "":
        raise ValueError("combination:repeat_prompt is missing prompt_to_repeat")
    return response.strip().lower().startswith(prompt)


def _check_two_responses(response: str, kwargs: Mapping[str, Any]) -> bool:
    _no_args(kwargs, "combination:two_responses")
    valid: list[str] = []
    parts = response.split("******")
    for index, part in enumerate(parts):
        if not part.strip():
            if index not in (0, len(parts) - 1):
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


_CHECKERS: dict[str, _Checker] = {
    "punctuation:no_comma": _check_no_comma,
    "change_case:english_lowercase": _check_english_lowercase,
    "change_case:english_capital": _check_english_capital,
    "length_constraints:number_words": _check_number_words,
    "length_constraints:number_sentences": _check_number_sentences,
    "length_constraints:number_paragraphs": _check_number_paragraphs,
    "length_constraints:nth_paragraph_first_word": _check_nth_paragraph,
    "detectable_format:number_bullet_lists": _check_bullets,
    "detectable_format:json_format": _check_json,
    "detectable_format:title": _check_title,
    "detectable_format:number_highlighted_sections": _check_highlights,
    "detectable_format:multiple_sections": _check_sections,
    "detectable_format:constrained_response": _check_constrained,
    "keywords:existence": _check_existence,
    "keywords:forbidden_words": _check_forbidden,
    "keywords:frequency": _check_frequency,
    "keywords:letter_frequency": _check_letter_frequency,
    "startend:end_checker": _check_end,
    "startend:quotation": _check_quotation,
    "detectable_content:postscript": _check_postscript,
    "detectable_content:number_placeholders": _check_placeholders,
    "combination:repeat_prompt": _check_repeat,
    "combination:two_responses": _check_two_responses,
}

INSTRUCTION_IDS = frozenset(_CHECKERS)


def check_instructions(
    response: str,
    instruction_id_list: Sequence[str],
    kwargs: Sequence[Mapping[str, Any]],
) -> list[bool]:
    """Whether ``response`` follows each instruction, in order, under the strict as-written rule.

    A response that is empty after stripping fails every instruction. ``kwargs`` aligns with
    ``instruction_id_list``. An unknown id raises.
    """
    if len(instruction_id_list) != len(kwargs):
        raise ValueError("instruction_id_list and kwargs differ in length")
    unknown = [instruction_id for instruction_id in instruction_id_list if instruction_id not in _CHECKERS]
    if unknown:
        raise ValueError(f"unsupported instruction ids: {unknown}")
    if not response.strip():
        for instruction_id, arguments in zip(instruction_id_list, kwargs, strict=True):
            _CHECKERS[instruction_id]("x", arguments)
        return [False] * len(instruction_id_list)
    return [
        _CHECKERS[instruction_id](response, arguments)
        for instruction_id, arguments in zip(instruction_id_list, kwargs, strict=True)
    ]
