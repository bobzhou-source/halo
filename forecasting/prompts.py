"""Prompt rendering for one forecasting row.

The forecast date is written in the user text. Train and eval both call
`build_messages`, so neither side passes a template `current_date`.
"""

from __future__ import annotations

from datetime import date

REASONING_EFFORT = "medium"
EVIDENCE_HEADER = "Evidence published before this date:"

_SYSTEM = (
    "You are a careful probabilistic forecaster. Give the probability that the "
    "question resolves YES, using only information available on the stated date. "
    "Do not use hindsight or anything that would have been learned after that date. "
    "Stay calibrated: when you say 0.70, events like this should happen about 70 percent "
    "of the time. Reason briefly, then stop."
)

_SEARCH_SYSTEM = (
    f"{_SYSTEM.removesuffix(' Reason briefly, then stop.')} "
    "You can look things up in an archive of news articles published before the stated date: "
    "search_archive finds articles and open_article reads one. Look up only what would change your "
    "forecast; one or two lookups are usually enough. Reason briefly, then stop."
)
# Sent as a user turn once the tool budget is spent, with tool_choice "none".
FINAL_NUDGE = (
    "No more tool calls are available; do not call a tool. Write the Prior, Evidence and Update lines, then your "
    "final forecast as <answer>P</answer>."
)
_ANSWER_INSTRUCTION = (
    "End your answer with <answer>P</answer>. P is a decimal probability in [0, 1] that the question resolves YES."
)
# Separates the prior from the evidence-driven revision, so the two can be scored apart.
_REVISION_INSTRUCTION = (
    "When you answer, write three short lines first:\n"
    "Prior: the probability you would give from base rates alone, before any lookup, as a decimal.\n"
    'Evidence: what the archive showed that bears on the question, or "none found".\n'
    "Update: up, down or none, and why.\n"
    f"{_ANSWER_INSTRUCTION}"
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


def build_search_messages(row: dict, max_tool_turns: int) -> list[dict]:
    """System and user messages for one row answered with the archive tools, asking for the prior, the evidence and
    the update before the answer."""
    blocks = _question_blocks(row)
    blocks.append(
        f"The archive holds news articles published before {row['forecast_due_date']}. "
        f"You have at most {max_tool_turns} rounds of tool calls."
    )
    blocks.append(_REVISION_INSTRUCTION)
    return [
        {"role": "system", "content": _SEARCH_SYSTEM},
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
