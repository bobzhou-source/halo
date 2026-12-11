"""Thinking-on clinical evidence verification: the reply format, its parser, citation grounding, and the rank-safe
reward offline GRPO groups are scored with.

A reply reasons inside the think block, then ends with an ``Evidence:`` quote from the context, a stated
``Confidence:`` and the ``Answer:`` letter.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from scripts.clinical_framing.framing import OPTION_DEFINITIONS, RESPONSE_INSTRUCTION, RenderedPrompt

REASONING_INSTRUCTION = (
    "Reason about the evidence, then end your reply with exactly these three lines:\n"
    'Evidence: "<one sentence copied word for word from the context that decides the answer, or none if the '
    'context does not decide it>"\n'
    "Confidence: <the probability, from 0.00 to 1.00, that your answer is correct>\n"
    "Answer: <the letter of the correct option>"
)
END_THINK = "</think>"
NO_EVIDENCE = "none"
# A quote shorter than this matches too much of any abstract to count as a citation.
MIN_QUOTE_CHARS = 20
# Reward tiers: a correct reply outranks every wrong one, and among correct replies a grounded one outranks every
# ungrounded one, whatever their calibration and efficiency terms. Among wrong replies the confidence and
# name-override penalties may outweigh grounding, so a hedged wrong answer can beat a confident cited one.
CORRECT_WEIGHT = 2.0
GROUNDED_WEIGHT = 1.0
CALIBRATION_WEIGHT = 0.9
EFFICIENCY_WEIGHT = 0.09
NAME_OVERRIDE_PENALTY = 0.5
FAILURE_REWARD = -2.0
# A reply that repeats one line this often is a doom loop even when it closed its think block.
DOOM_LINE_REPEATS = 5
DOOM_LINE_MIN_CHARS = 20

POSITIVE_NAMES = frozenset({"YES", "TRUE", "PASS", "ACCEPT", "POSITIVE", "VALID", "ENTAILMENT", "SAFE", "BENIGN"})
NEGATIVE_NAMES = frozenset(
    {"NO", "FALSE", "FAIL", "REJECT", "NEGATIVE", "INVALID", "CONTRADICTION", "UNSAFE", "MALIGNANT"}
)
_DEFINITION_POLARITY = {
    OPTION_DEFINITIONS["YES"]: 1,
    OPTION_DEFINITIONS["ENTAILMENT"]: 1,
    OPTION_DEFINITIONS["NO"]: -1,
    OPTION_DEFINITIONS["CONTRADICTION"]: -1,
}
assert EFFICIENCY_WEIGHT + CALIBRATION_WEIGHT < GROUNDED_WEIGHT < CORRECT_WEIGHT - CALIBRATION_WEIGHT

_ANSWER = re.compile(r"^\s*\**Answer\**\s*:\s*\**\s*\(?\[?([A-D])\b", re.IGNORECASE | re.MULTILINE)
_CONFIDENCE = re.compile(
    r"^\s*\**Confidence\**\s*:\s*\**\s*([01](?:\.\d+)?|\.\d+)(\s*%)?", re.IGNORECASE | re.MULTILINE
)
_PERCENT = re.compile(r"^\s*\**Confidence\**\s*:\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%", re.IGNORECASE | re.MULTILINE)
_EVIDENCE = re.compile(r"^\s*\**Evidence\**\s*:\s*\**\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2013": "-", "\u2014": "-"})


@dataclass(frozen=True)
class ParsedReply:
    """One generated reply split at its think block. ``letter``, ``confidence`` and ``evidence`` are ``None`` when
    the final text does not give them; ``evidence`` is :data:`NO_EVIDENCE` when the reply declares none."""

    thinking: str
    final: str
    closed_thinking: bool
    letter: str | None
    confidence: float | None
    evidence: str | None


def build_reasoning_user_text(rendered: RenderedPrompt) -> str:
    """The framing's user text with the one-letter instruction replaced by :data:`REASONING_INSTRUCTION`."""
    if not rendered.user_text.endswith(RESPONSE_INSTRUCTION):
        raise ValueError(f"{rendered.uid} does not end with the one-letter instruction")
    return rendered.user_text.removesuffix(RESPONSE_INSTRUCTION) + REASONING_INSTRUCTION


def resolve_reasoning_user_text(user_text: str) -> str:
    """:func:`build_reasoning_user_text` for a user text already rendered with the one-letter instruction."""
    if not user_text.endswith(RESPONSE_INSTRUCTION):
        raise ValueError("user text does not end with the one-letter instruction")
    return user_text.removesuffix(RESPONSE_INSTRUCTION) + REASONING_INSTRUCTION


def resolve_context(user_text: str) -> str:
    """The context block of a rendered user text."""
    head, sep, rest = user_text.partition("Context:\n")
    context, sep2, _ = rest.partition("\n\nQuestion:\n")
    if head or not sep or not sep2:
        raise ValueError("user text has no Context:/Question: blocks")
    return context


def parse_reply(text: str) -> ParsedReply:
    """Split a reply generated after the thinking-on prefix (``<think>\\n``) and read its last answer lines."""
    thinking, sep, final = text.partition(END_THINK)
    if not sep:
        return ParsedReply(thinking=text, final="", closed_thinking=False, letter=None, confidence=None, evidence=None)
    letters = _ANSWER.findall(final)
    return ParsedReply(
        thinking=thinking,
        final=final,
        closed_thinking=True,
        letter=letters[-1].upper() if letters else None,
        confidence=_parse_confidence(final),
        evidence=_parse_evidence(final),
    )


def _parse_confidence(final: str) -> float | None:
    percents = _PERCENT.findall(final)
    if percents:
        value = float(percents[-1]) / 100
        return value if 0.0 <= value <= 1.0 else None
    matches = _CONFIDENCE.findall(final)
    if not matches:
        return None
    value = float(matches[-1][0])
    return value if 0.0 <= value <= 1.0 else None


def _parse_evidence(final: str) -> str | None:
    matches = _EVIDENCE.findall(final)
    if not matches:
        return None
    quote = matches[-1].strip().strip('"\u201c\u201d').strip()
    return NO_EVIDENCE if normalize_quote(quote) in ("none", "none.", "n/a") else quote


def normalize_quote(text: str) -> str:
    """Lowercase, straight quotes and hyphens, collapsed whitespace, no surrounding quote marks, ellipses or end
    punctuation."""
    text = text.translate(_QUOTES).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text.strip(" \"'.,;:…").removesuffix("...").strip()


def is_grounded(evidence: str | None, context: str) -> bool:
    """Whether ``evidence`` is a quote of at least :data:`MIN_QUOTE_CHARS` characters found in ``context`` after
    :func:`normalize_quote` on both."""
    if evidence is None or evidence == NO_EVIDENCE:
        return False
    quote = normalize_quote(evidence)
    return len(quote) >= MIN_QUOTE_CHARS and quote in normalize_quote(context)


def resolve_abstain_index(rendered: RenderedPrompt) -> int | None:
    """The option whose definition says the evidence is insufficient, or ``None`` for a two-option item."""
    abstain = OPTION_DEFINITIONS["ABSTAIN"]
    return rendered.definitions.index(abstain) if abstain in rendered.definitions else None


def is_name_override(rendered: RenderedPrompt, chosen: int) -> bool:
    """A wrong pick whose option name carries the polarity of the gold option's definition: the reply followed the
    label's name instead of its definition."""
    if chosen == rendered.gold_index:
        return False
    gold_polarity = _DEFINITION_POLARITY.get(rendered.definitions[rendered.gold_index])
    name = rendered.names[chosen]
    name_polarity = 1 if name in POSITIVE_NAMES else -1 if name in NEGATIVE_NAMES else None
    return gold_polarity is not None and name_polarity == gold_polarity


def is_doom_loop(text: str) -> bool:
    """Whether one line of at least :data:`DOOM_LINE_MIN_CHARS` characters repeats :data:`DOOM_LINE_REPEATS` times."""
    lines = Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= DOOM_LINE_MIN_CHARS)
    return bool(lines) and max(lines.values()) >= DOOM_LINE_REPEATS


@dataclass(frozen=True)
class ReplyScore:
    """A reply's primary reward and the facts it was built from. ``failed`` marks a truncated, looping or unreadable
    reply, which takes :data:`FAILURE_REWARD`; ``top_tier`` marks a correct, grounded one, the only kind the
    efficiency term ranks."""

    primary: float
    failed: bool
    correct: bool
    grounded: bool
    name_override: bool
    top_tier: bool


def score_reply(rendered: RenderedPrompt, reply: ParsedReply, truncated: bool) -> ReplyScore:
    """The primary reward: :data:`FAILURE_REWARD` for a truncated, looping or letterless reply, else
    ``CORRECT_WEIGHT * correct + GROUNDED_WEIGHT * grounded - CALIBRATION_WEIGHT * (confidence - correct)^2``, less
    :data:`NAME_OVERRIDE_PENALTY` on a name override. A missing confidence scores as the worst one. On a gold that
    abstains, "grounded" means the reply invented no quote: ``none`` or a real one."""
    letter_index = rendered.letters.index(reply.letter) if reply.letter in rendered.letters else None
    if truncated or letter_index is None or is_doom_loop(reply.thinking):
        return ReplyScore(FAILURE_REWARD, True, False, False, False, False)
    correct = letter_index == rendered.gold_index
    context = resolve_context(rendered.user_text)
    if rendered.gold_index == resolve_abstain_index(rendered):
        grounded = reply.evidence == NO_EVIDENCE or is_grounded(reply.evidence, context)
    else:
        grounded = is_grounded(reply.evidence, context)
    confidence = reply.confidence if reply.confidence is not None else 1.0 - float(correct)
    override = is_name_override(rendered, letter_index)
    primary = (
        CORRECT_WEIGHT * correct
        + GROUNDED_WEIGHT * grounded
        - CALIBRATION_WEIGHT * (confidence - float(correct)) ** 2
        - NAME_OVERRIDE_PENALTY * override
    )
    return ReplyScore(primary, False, correct, grounded, override, correct and grounded)


def resolve_group_rewards(scores: Sequence[ReplyScore], thinking_tokens: Sequence[int]) -> list[float]:
    """Each reply's primary reward, plus up to :data:`EFFICIENCY_WEIGHT` for the correct, grounded replies by their
    think length's rank among them: the shortest gets the whole term, the longest none, a lone one the whole term.
    The term is smaller than the gap between (correct, grounded) tiers, so it reorders replies only inside the top
    tier."""
    if len(scores) != len(thinking_tokens):
        raise ValueError("one think length per reply")
    top = sorted((thinking_tokens[i], i) for i, score in enumerate(scores) if score.top_tier)
    bonus = [0.0] * len(scores)
    for rank, (_, index) in enumerate(top):
        bonus[index] = EFFICIENCY_WEIGHT * (1.0 - rank / (len(top) - 1)) if len(top) > 1 else EFFICIENCY_WEIGHT
    return [score.primary + extra for score, extra in zip(scores, bonus, strict=True)]
