"""Prompt rendering for one forecasting row.

The forecast date is written in the user text. Train and eval both call
`build_messages`, so neither side passes a template `current_date`.
"""

from __future__ import annotations

import hashlib
from datetime import date

REASONING_EFFORT = "high"
EVIDENCE_HEADER = "Evidence published before this date:"
# Share of training questions that get one of the paraphrases; the rest get the eval prompt.
PARAPHRASE_SHARE = 0.6

_SYSTEM = (
    "You are a careful probabilistic forecaster. Give the probability that the "
    "question resolves YES, using only information available on the stated date. "
    "Do not use hindsight or anything that would have been learned after that date. "
    "Stay calibrated: when you say 0.70, events like this should happen about 70 percent "
    "of the time."
)

_SEARCH_SYSTEM = (
    f"{_SYSTEM} You can research the question on the web as it stood before the stated date: web_search finds "
    "pages, by relevance or newest first and optionally within a recent window, and fetch_page reads one in full."
)
# Sent as a user turn once the tool budget is spent, with tool_choice "none".
FINAL_NUDGE = (
    "No more tool calls are available; do not call a tool. Give your final forecast now, ending with "
    "<answer>P</answer>."
)
_ANSWER_INSTRUCTION = (
    "End your answer with <answer>P</answer>. P is a decimal probability in [0, 1] that the question resolves YES."
)
_BUDGET_NOTE = (
    "Search results only include pages published before {due}. You have at most {turns} rounds of tool calls."
)
# Training paraphrases of the search prompt: a system message, a tool-budget note and an answer instruction.
_PARAPHRASES = (
    (
        "You forecast real-world events. For the question below, estimate how likely it is to resolve YES as of the "
        "date given, without using anything that happened later. Good forecasts are calibrated: of the things you "
        "call 30 percent, about three in ten should happen. Two tools are available: web_search to find pages "
        "published before that date, and fetch_page to read one.",
        "Only pages from before {due} can be found. Tool calls are limited to {turns} rounds.",
        "Finish with your probability of YES written as <answer>P</answer>, where P is a decimal between 0 and 1.",
    ),
    (
        "Act as a superforecaster. Work out the chance that this question resolves YES, standing on the stated "
        "date and knowing nothing after it. Use web_search and fetch_page to check the facts that matter, weigh "
        "base rates against the specifics, and commit to an honest number.",
        "The search index stops the day before {due}. You may use up to {turns} rounds of tool calls.",
        "The last thing you write must be <answer>P</answer>, with P your probability of YES from 0 to 1.",
    ),
    (
        "Your job is to put a probability on a yes/no question about the future. Treat the stated date as today; "
        "later events are unknown to you. You can search the web as of that date with web_search and open a result "
        "with fetch_page. Say what you actually believe: neither hedge toward 0.5 nor overstate confidence.",
        "Nothing published on or after {due} is searchable. There is room for {turns} rounds of tool calls.",
        "Close with <answer>P</answer>. P is the probability, as a decimal in [0, 1], that the answer is YES.",
    ),
    (
        "Below is a prediction-market style question. Estimate the probability it resolves YES given what could be "
        "known on the stated date. web_search returns pages published before then, sorted by relevance or by "
        "date, and fetch_page returns the text of one page. A well-calibrated answer matters more than a bold one.",
        "Pages are dated before {due}. Plan for at most {turns} rounds of tool calls.",
        "Put your final probability of YES at the very end as <answer>P</answer>, P being a decimal from 0 to 1.",
    ),
    (
        "You are an analyst asked for a probability, not a verdict. Decide how likely the question is to resolve "
        "YES as of the stated date, using no hindsight. Look things up with web_search and read sources with "
        "fetch_page when that would change your estimate.",
        "Search covers pages published before {due}, and you get {turns} rounds of tool calls at most.",
        "Your reply ends with <answer>P</answer>: P is a decimal probability of YES between 0 and 1.",
    ),
    (
        "Forecast the question that follows. Imagine it is the stated date: you know the world up to then and "
        "nothing beyond. The web_search tool finds pages from before that date and fetch_page opens one. Aim for "
        "probabilities that would hold up over many similar questions.",
        "Every search result predates {due}. No more than {turns} rounds of tool calls are allowed.",
        "Then state the probability of YES as <answer>P</answer>, with P a decimal in [0, 1], and stop.",
    ),
    (
        "Give a calibrated probability that the question resolves YES. Reason from the situation on the stated "
        "date only. You have a search tool (web_search, which can sort by date and limit results to recent days) "
        "and a reader (fetch_page) over pages published before that date.",
        "The tools see nothing from {due} onward. Up to {turns} rounds of tool calls are available.",
        "Write the final probability of YES as <answer>P</answer> at the end; P is a decimal between 0 and 1.",
    ),
    (
        "How likely is it that the question below resolves YES? Answer as a forecaster would on the stated date, "
        "before the outcome is known. Use web_search to find reporting from before that date and fetch_page to "
        "read it. When you say 0.8, things like this should happen about four times in five.",
        "Only reporting from before {due} is indexed, and tool use is capped at {turns} rounds.",
        "End with <answer>P</answer>, where P, a decimal in [0, 1], is your probability that it resolves YES.",
    ),
)

_USER_CHAR_BUDGET = 4000
_SNIPPET_CHARS = 600


def _clip(text: str, limit: int) -> str:
    folded = " ".join(text.split())
    if len(folded) <= limit:
        return folded
    cut = folded[:limit].rsplit(" ", 1)[0]
    return cut if len(cut) >= limit // 2 else folded[:limit]


def _evidence_lines(evidence: list[dict], snippet_chars: int) -> str:
    lines = [EVIDENCE_HEADER]
    for index, item in enumerate(evidence, start=1):
        title = _clip(str(item.get("title") or ""), 180)
        published = str(item.get("published") or "")
        url = str(item.get("url") or "").strip()
        snippet = _clip(str(item.get("snippet") or ""), snippet_chars)
        lines.append(f"[{index}] {title} (published {published})\n{url}\n{snippet}".rstrip())
    return "\n".join(lines)


def _question_blocks(row: dict) -> list[str]:
    blocks = [f"Question:\n{str(row['question']).strip()}"]
    background = str(row.get("background") or "").strip()
    if background:
        blocks.append(f"Background:\n{background}")
    criteria = str(row.get("resolution_criteria") or "").strip()
    if criteria:
        blocks.append(f"Resolution criteria:\n{criteria}")
    blocks.append(f"Today is {row['forecast_due_date']}. Information after this date must not be assumed.")
    return blocks


def budget_line(rounds_left: int, calls_left: int) -> str:
    """The line closing a round of tool replies: what is left of the tool budget, so the last round is no surprise."""
    if rounds_left <= 0 or calls_left <= 0:
        return "[Tool budget spent. Your next message must be the final forecast.]"
    return f"[Tool budget left: {calls_left} calls over {rounds_left} rounds.]"


def training_variant(item_id: str) -> int | None:
    """The paraphrase a training question is asked in, fixed by its id: an index into the paraphrases for
    :data:`PARAPHRASE_SHARE` of the ids, ``None`` (the eval prompt) for the rest."""
    digest = hashlib.sha256(f"paraphrase\n{item_id}".encode()).digest()
    if int.from_bytes(digest[:8], "big") / 2**64 >= PARAPHRASE_SHARE:
        return None
    return digest[8] % len(_PARAPHRASES)


def build_search_messages(row: dict, max_tool_turns: int, variant: int | None = None) -> list[dict]:
    """System and user messages for one row answered with the search tools, asking only for a final
    ``<answer>P</answer>``. ``variant`` picks a training paraphrase; ``None`` is the eval prompt."""
    system, note, instruction = (
        (_SEARCH_SYSTEM, _BUDGET_NOTE, _ANSWER_INSTRUCTION) if variant is None else _PARAPHRASES[variant]
    )
    blocks = _question_blocks(row)
    blocks.append(note.format(due=row["forecast_due_date"], turns=max_tool_turns))
    blocks.append(instruction)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(blocks)},
    ]


def build_messages(row: dict) -> list[dict]:
    """System and user messages for one row, ending in an `<answer>P</answer>` instruction."""
    due = str(row["forecast_due_date"])
    blocks = _question_blocks(row)
    evidence = row.get("evidence") or []
    if evidence:
        forecast_day = date.fromisoformat(due)
        if any(date.fromisoformat(item["published"]) >= forecast_day for item in evidence):
            raise ValueError(f"evidence was published on or after the forecast date ({due})")
    snippet_chars = _SNIPPET_CHARS
    evidence_at = len(blocks)
    if evidence:
        blocks.append(_evidence_lines(evidence, snippet_chars))
    else:
        blocks.append("No dated evidence was retrieved. Use only the question, the criteria, and the date.")
    blocks.append(_ANSWER_INSTRUCTION)
    user = "\n\n".join(blocks)
    while len(user) > _USER_CHAR_BUDGET and evidence and snippet_chars > 120:
        snippet_chars = max(120, snippet_chars * 2 // 3)
        blocks[evidence_at] = _evidence_lines(evidence, snippet_chars)
        user = "\n\n".join(blocks)
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user},
    ]
