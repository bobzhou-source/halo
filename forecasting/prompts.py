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


def build_messages(row: dict) -> list[dict]:
    """System and user messages for one row, ending in an `<answer>P</answer>` instruction."""
    due = str(row["forecast_due_date"])
    blocks = [f"Question:\n{str(row['question']).strip()}"]
    background = str(row.get("background") or "").strip()
    if background:
        blocks.append(f"Background:\n{background}")
    criteria = str(row.get("resolution_criteria") or "").strip()
    if criteria:
        blocks.append(f"Resolution criteria:\n{criteria}")
    blocks.append(f"Today is {due}. Information after this date must not be assumed.")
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
    blocks.append(
        "End your answer with <answer>P</answer>. P is a decimal probability in [0, 1] that the question resolves YES."
    )
    user = "\n\n".join(blocks)
    while len(user) > _USER_CHAR_BUDGET and evidence and snippet_chars > 120:
        snippet_chars = max(120, snippet_chars * 2 // 3)
        blocks[evidence_at] = _evidence_lines(evidence, snippet_chars)
        user = "\n\n".join(blocks)
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": user},
    ]
