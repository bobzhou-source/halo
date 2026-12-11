"""Lightning tokenizer checks for single-token option letters.

The generation prompt must end in an empty think span, and each letter must be
its own token on that boundary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from scripts.clinical_framing.framing import LETTERS, Example, build_messages, render

_THINK_CLOSE = "<think></think>"


def encode_text(tokenizer: Any, text: str) -> list[int]:
    """Token ids of text with no special tokens added around it."""
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if isinstance(encoded, list):
        return encoded
    ids = getattr(encoded, "ids", None)
    if ids is not None:
        return list(ids)
    return list(encoded)


def load_tokenizer(tokenizer_dir: str | Path) -> Any:
    """Load a local tokenizer and attach its chat template."""
    directory = Path(tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    template = (directory / "chat_template.jinja").read_text(encoding="utf-8")
    if not template.strip():
        raise ValueError("chat_template.jinja is empty")
    tokenizer.chat_template = template
    return tokenizer


def chat_prompt_token_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Token ids of a user turn plus the generation prompt, thinking disabled."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    if not isinstance(rendered, str):
        raise ValueError("chat template did not render a string")
    return encode_text(tokenizer, rendered)


def _generation_prefix(tokenizer: Any, user_text: str) -> str:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    if not isinstance(rendered, str):
        raise ValueError("chat template did not render a string")
    return rendered


def _letter_ids(tokenizer: Any, prefix: str) -> dict[str, int]:
    """Map each option letter to the single token id of prefix plus that letter."""
    mapping: dict[str, int] = {}
    for letter in LETTERS:
        text = f"{prefix}{letter}"
        ids = encode_text(tokenizer, text)
        if len(ids) != 1:
            raise ValueError(f"option letter {text!r} encoded to {len(ids)} tokens")
        mapping[letter] = ids[0]
    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"option letter token ids are not distinct: {mapping}")
    return mapping


def audit_tokenizer(tokenizer: Any) -> dict[str, Any]:
    """Verify letter tokens and the think-span boundary. Raise when either fails."""
    bare = _letter_ids(tokenizer, "")
    spaced = _letter_ids(tokenizer, " ")
    example = Example(
        uid="tokenizer-audit",
        dataset="pqa_artificial",
        split="train",
        item_id="audit",
        cond="C",
        question="Does the cited evidence answer the question?",
        context="A randomized report compared the two arms.",
        label_space=("YES", "NO", "ABSTAIN"),
        gold="YES",
        eligible=True,
        cluster_id="audit",
        meta={},
    )
    rendered = render(example, "canonical")
    prefix = _generation_prefix(tokenizer, rendered.user_text)
    if not prefix.endswith(_THINK_CLOSE):
        raise ValueError("generation prompt does not end with <think></think>")
    prefix_ids = encode_text(tokenizer, prefix)
    templated = tokenizer.apply_chat_template(
        build_messages(rendered),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    if list(templated) != prefix_ids:
        raise ValueError("apply_chat_template token ids differ from encode of the generation prompt")
    boundary: dict[str, bool] = {}
    for letter in LETTERS:
        combined = encode_text(tokenizer, prefix + letter)
        if combined != prefix_ids + [bare[letter]]:
            raise ValueError(f"letter {letter} is not a single token at the generation boundary")
        boundary[letter] = True
    gold_letter = rendered.letters[rendered.gold_index]
    full = tokenizer.apply_chat_template(
        build_messages(rendered) + [{"role": "assistant", "content": gold_letter}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if not isinstance(full, str) or not full.startswith(prefix):
        raise ValueError("SFT row rendering does not start with the generation prompt")
    return {
        "bare_token_ids": bare,
        "spaced_token_ids": spaced,
        "prefix_endswith": _THINK_CLOSE,
        "letter_is_boundary_token": boundary,
        "sft_row_startswith_prefix": True,
        "template_ids_match_encode": True,
        "sft_letter": gold_letter,
    }
