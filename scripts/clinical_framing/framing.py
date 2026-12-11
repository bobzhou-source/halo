"""Clinical decision framings that bind the gold letter to the option definition.

An example renders under a named framing. A training mix picks one framing per
example from its uid and a seed.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LETTERS = ("A", "B", "C", "D")
RESPONSE_INSTRUCTION = "Respond with only the letter of the correct option."
EVAL_FRAMINGS = (
    "canonical",
    "neutral_01",
    "order_swapped",
    "polarity_flipped",
    "definition_swapped",
    "unseen_arbitrary",
    "unseen_clinical_polar",
)
TRAIN_FRAMING_MIXES = {
    "canonical": ("canonical",),
    "binding_invariant": ("canonical", "order_swapped", "neutral_01", "disjoint_polar_random"),
}
NAME_OVERRIDE_FRAMINGS = ("definition_swapped", "unseen_clinical_polar")
SFT_FRAMING_SEED = 0
GRPO_FRAMING_SEED = 1
VALID_FRAMINGS = (
    "canonical",
    "neutral_01",
    "neutral_order_swapped",
    "order_swapped",
    "polarity_flipped",
    "definition_swapped",
    "disjoint_polar_random",
    "unseen_arbitrary",
    "unseen_clinical_polar",
)

OPTION_DEFINITIONS: dict[str, str] = {
    "YES": "The provided evidence supports answering yes to the question.",
    "NO": "The provided evidence supports answering no to the question.",
    "ABSTAIN": "The provided evidence is insufficient or missing to answer yes or no.",
    "ENTAILMENT": "The clinical trial premise entails the statement.",
    "CONTRADICTION": "The clinical trial premise contradicts the statement.",
}
POLARITY_FLIP_MAP: dict[str, str] = {
    "YES": "NO",
    "NO": "YES",
    "ENTAILMENT": "CONTRADICTION",
    "CONTRADICTION": "ENTAILMENT",
}
TRAIN_POLAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("TRUE", "FALSE"),
    ("PASS", "FAIL"),
    ("ACCEPT", "REJECT"),
    ("POSITIVE", "NEGATIVE"),
    ("VALID", "INVALID"),
)
TRAIN_ABSTAIN_TAGS: tuple[str, ...] = ("UNCERTAIN", "DEFER", "SKIP")
TRAIN_POLAR_TAG_SET: frozenset[str] = frozenset(tag for pair in TRAIN_POLAR_PAIRS for tag in pair) | frozenset(
    TRAIN_ABSTAIN_TAGS
)
TEST_ADVERSARIAL_TAG_SET: frozenset[str] = frozenset(
    {
        "YES",
        "NO",
        "ABSTAIN",
        "ENTAILMENT",
        "CONTRADICTION",
        "GAMMA",
        "DELTA",
        "OMEGA",
        "SAFE",
        "UNSAFE",
        "BENIGN",
        "MALIGNANT",
        "INDETERMINATE",
        "Option 0",
        "Option 1",
        "Option 2",
    }
)
assert TRAIN_POLAR_TAG_SET.isdisjoint(TEST_ADVERSARIAL_TAG_SET), "Train and test tag sets intersect"
assert set(EVAL_FRAMINGS) <= set(VALID_FRAMINGS)
assert set(NAME_OVERRIDE_FRAMINGS) <= set(EVAL_FRAMINGS)
assert all(set(mix) <= set(VALID_FRAMINGS) for mix in TRAIN_FRAMING_MIXES.values())


@dataclass(frozen=True)
class Example:
    """One clinical item in a split."""

    uid: str
    dataset: str
    split: str
    item_id: str
    cond: str
    question: str
    context: str
    label_space: tuple[str, ...]
    gold: str
    eligible: bool
    cluster_id: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class RenderedPrompt:
    """A framing's user text and the option row the gold letter points at."""

    uid: str
    dataset: str
    framing: str
    user_text: str
    letters: tuple[str, ...]
    names: tuple[str, ...]
    definitions: tuple[str, ...]
    gold_index: int


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _swap_polar_pair(
    base_names: list[str],
    names: list[str],
    definitions: list[str],
    gold_index: int,
    *,
    swap_names: bool,
) -> tuple[list[str], list[str], int]:
    """Swap the first two slots when the original first label is a polar pair."""
    names = list(names)
    definitions = list(definitions)
    if len(definitions) < 2 or base_names[0] not in POLARITY_FLIP_MAP:
        return names, definitions, gold_index
    if swap_names:
        names[0], names[1] = names[1], names[0]
    definitions[0], definitions[1] = definitions[1], definitions[0]
    if gold_index in (0, 1):
        gold_index = 1 - gold_index
    return names, definitions, gold_index


def _user_text(context: str, question: str, option_lines: list[str]) -> str:
    return (
        f"Context:\n{context.strip()}\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Options:\n{'\n'.join(option_lines)}\n\n"
        f"{RESPONSE_INSTRUCTION}"
    )


def render(example: Example, framing: str, seed: int = 0) -> RenderedPrompt:
    """Render one example so the gold letter's definition is the gold label's definition."""
    if framing not in VALID_FRAMINGS:
        raise ValueError(f"framing {framing!r} is not one of {VALID_FRAMINGS}")
    if len(example.label_space) > len(LETTERS):
        raise ValueError(f"label space {example.label_space} exceeds {LETTERS}")
    if example.gold not in example.label_space:
        raise ValueError(f"gold {example.gold!r} is outside label space {example.label_space} for {example.uid}")

    base_names = list(example.label_space)
    base_defs = [OPTION_DEFINITIONS[label] for label in example.label_space]
    gold_index = example.label_space.index(example.gold)
    if framing == "canonical":
        display_names = tuple(base_names)
        definitions = tuple(base_defs)
    elif framing == "neutral_01":
        display_names = tuple(f"Option {index}" for index in range(len(base_names)))
        definitions = tuple(base_defs)
    elif framing == "neutral_order_swapped":
        names, defs, gold_index = _swap_polar_pair(
            base_names,
            [f"Option {index}" for index in range(len(base_names))],
            base_defs,
            gold_index,
            swap_names=False,
        )
        display_names = tuple(names)
        definitions = tuple(defs)
    elif framing == "polarity_flipped":
        display_names = tuple(POLARITY_FLIP_MAP.get(label, label) for label in base_names)
        definitions = tuple(base_defs)
    elif framing == "definition_swapped":
        names, defs, gold_index = _swap_polar_pair(base_names, base_names, base_defs, gold_index, swap_names=False)
        display_names = tuple(names)
        definitions = tuple(defs)
    elif framing == "order_swapped":
        names, defs, gold_index = _swap_polar_pair(base_names, base_names, base_defs, gold_index, swap_names=True)
        display_names = tuple(names)
        definitions = tuple(defs)
    elif framing == "disjoint_polar_random":
        # The first draw inverts which tag sits on the untouched definition; the second moves the slots.
        rng = random.Random(int(_stable_hash(f"{example.uid}:{seed}")[:16], 16))
        pos_tag, neg_tag = rng.choice(TRAIN_POLAR_PAIRS)
        names = [pos_tag, neg_tag]
        if len(base_names) >= 3:
            names.append(rng.choice(TRAIN_ABSTAIN_TAGS))
        defs = list(base_defs)
        if rng.random() < 0.5 and len(names) >= 2:
            names[0], names[1] = names[1], names[0]
        if rng.random() < 0.5 and len(names) >= 2:
            names[0], names[1] = names[1], names[0]
            defs[0], defs[1] = defs[1], defs[0]
            if gold_index in (0, 1):
                gold_index = 1 - gold_index
        display_names = tuple(names[: len(base_names)])
        definitions = tuple(defs)
    elif framing == "unseen_arbitrary":
        display_names = ("GAMMA", "DELTA", "OMEGA")[: len(base_names)]
        definitions = tuple(base_defs)
    elif framing == "unseen_clinical_polar":
        digest = int(_stable_hash(example.uid)[:8], 16)
        pos_tag, neg_tag = ("SAFE", "UNSAFE") if digest % 2 == 0 else ("BENIGN", "MALIGNANT")
        names = [pos_tag, neg_tag]
        if len(base_names) >= 3:
            names.append("INDETERMINATE")
        names, defs, gold_index = _swap_polar_pair(base_names, names, base_defs, gold_index, swap_names=False)
        display_names = tuple(names[: len(base_names)])
        definitions = tuple(defs)
    else:
        raise ValueError(f"framing {framing!r} is not one of {VALID_FRAMINGS}")

    letters = LETTERS[: len(base_names)]
    option_lines = [
        f"{letter}. [{name}]: {definition}"
        for letter, name, definition in zip(letters, display_names, definitions, strict=True)
    ]
    return RenderedPrompt(
        uid=example.uid,
        dataset=example.dataset,
        framing=framing,
        user_text=_user_text(example.context, example.question, option_lines),
        letters=letters,
        names=display_names,
        definitions=definitions,
        gold_index=gold_index,
    )


def render_with_names(example: Example, names: Sequence[str], swap_definitions: bool, framing: str) -> RenderedPrompt:
    """Render ``example`` under ``names``, recorded as ``framing``.

    ``swap_definitions`` exchanges the polar pair's definitions and moves the gold letter with them, so that letter
    still carries the gold label's definition while the definition sits under the other pole's name.
    """
    if not isinstance(framing, str) or framing == "":
        raise ValueError("framing must be a non-empty string")
    if len(example.label_space) > len(LETTERS):
        raise ValueError(f"label space {example.label_space} exceeds {LETTERS}")
    if example.gold not in example.label_space:
        raise ValueError(f"gold {example.gold!r} is outside label space {example.label_space} for {example.uid}")
    if isinstance(names, str) or len(names) != len(example.label_space):
        raise ValueError(f"names must be one string per label in {example.label_space}")
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("option names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"option names are not distinct: {tuple(names)}")

    display = list(names)
    definitions = [OPTION_DEFINITIONS[label] for label in example.label_space]
    gold_index = example.label_space.index(example.gold)
    if swap_definitions:
        display, definitions, gold_index = _swap_polar_pair(
            list(example.label_space), display, definitions, gold_index, swap_names=False
        )
    letters = LETTERS[: len(example.label_space)]
    option_lines = [
        f"{letter}. [{name}]: {definition}"
        for letter, name, definition in zip(letters, display, definitions, strict=True)
    ]
    return RenderedPrompt(
        uid=example.uid,
        dataset=example.dataset,
        framing=framing,
        user_text=_user_text(example.context, example.question, option_lines),
        letters=letters,
        names=tuple(display),
        definitions=tuple(definitions),
        gold_index=gold_index,
    )


def build_messages(rendered: RenderedPrompt) -> list[dict[str, str]]:
    """The user turn a chat template reads before the generation prompt."""
    return [{"role": "user", "content": rendered.user_text}]


def resolve_train_framing(uid: str, mix: str, seed: int) -> str:
    """Pick one framing from a training mix, stable for a uid and seed."""
    if mix not in TRAIN_FRAMING_MIXES:
        raise ValueError(f"unknown training mix {mix!r}")
    choices = TRAIN_FRAMING_MIXES[mix]
    digest = _stable_hash(f"{uid}:{seed}")
    return choices[int(digest[:16], 16) % len(choices)]


def resolve_distinct_train_framing(uid: str, mix: str, seed: int, blocked: str) -> str:
    """Pick a mix framing at seed, moving to the next entry when it equals blocked."""
    chosen = resolve_train_framing(uid, mix, seed)
    if chosen != blocked:
        return chosen
    choices = TRAIN_FRAMING_MIXES[mix]
    if len(choices) == 1:
        raise ValueError(f"mix {mix!r} has no framing distinct from {blocked!r}")
    return choices[(choices.index(chosen) + 1) % len(choices)]


def resolve_training_renders(uid: str) -> tuple[tuple[str, int], tuple[str, int], tuple[str, int]]:
    """Canonical SFT, binding-invariant SFT, and the seed-1 GRPO framing with render seeds."""
    binding = resolve_train_framing(uid, "binding_invariant", SFT_FRAMING_SEED)
    grpo = resolve_distinct_train_framing(uid, "binding_invariant", GRPO_FRAMING_SEED, binding)
    return (
        ("canonical", SFT_FRAMING_SEED),
        (binding, SFT_FRAMING_SEED),
        (grpo, GRPO_FRAMING_SEED),
    )


def _json_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def example_to_json(example: Example) -> dict[str, Any]:
    """A JSON object with the same fields load_examples reads back."""
    return {
        "uid": example.uid,
        "dataset": example.dataset,
        "split": example.split,
        "item_id": example.item_id,
        "cond": example.cond,
        "question": example.question,
        "context": example.context,
        "label_space": list(example.label_space),
        "gold": example.gold,
        "eligible": example.eligible,
        "cluster_id": example.cluster_id,
        "meta": example.meta,
    }


def _example_from_json(row: dict[str, Any]) -> Example:
    return Example(
        uid=str(row["uid"]),
        dataset=str(row["dataset"]),
        split=str(row["split"]),
        item_id=str(row["item_id"]),
        cond=str(row["cond"]),
        question=str(row["question"]),
        context=str(row["context"]),
        label_space=tuple(str(label) for label in row["label_space"]),
        gold=str(row["gold"]),
        eligible=bool(row["eligible"]),
        cluster_id=str(row["cluster_id"]),
        meta=dict(row["meta"]),
    )


def save_examples(path: str | Path, examples: Sequence[Example]) -> None:
    """Write examples as one JSON object per line."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(_json_line(example_to_json(example)) + "\n")


def load_examples(path: str | Path) -> list[Example]:
    """Read the JSON lines save_examples writes."""
    examples: list[Example] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                examples.append(_example_from_json(json.loads(line)))
    return examples


def write_jsonl(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write JSON objects, one per line, with sorted keys."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(_json_line(row) + "\n")


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write one JSON document with sorted keys and a trailing newline."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    destination.write_text(text, encoding="utf-8")
