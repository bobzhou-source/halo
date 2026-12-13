"""Offline GRPO on whole tool-using episodes: a completion holding assistant turns, tool replies and a user nudge
trains its assistant turns alone. Every assistant turn (tool-call turns and the final answer) gets a gradient at its
episode's centered advantage, and no tool or user token gets any."""

import json
from pathlib import Path

import pytest
import torch
from accelerate import PartialState

PartialState()

import scripts.training.grpo.offline as offline_script
from halo.data.collators.offline_grpo import (
    TOOL_MASK_COLUMN,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
    completion_loss_mask,
)
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from tests.common.models import MUSE_GLIMMER_30B, PINNED_REVISIONS
from tests.common.tokenizers import load_cached_tokenizer

TEMPLATE = Path(__file__).parents[3] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the archive.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    }
]
TOOL_TEXT = "Ballot counts released by the county clerk"
NUDGE = "Give your final forecast now."


def _call_turn(thought: str, query: str, call_id: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "reasoning_content": thought,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "web_search", "arguments": json.dumps({"query": query})},
            }
        ],
    }


def _reply(call_id: str, text: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "name": "web_search", "content": text}


def _answer(thought: str, probability: str) -> dict:
    return {"role": "assistant", "content": f"<answer>{probability}</answer>", "reasoning_content": thought}


ROW = {
    "prompt": [
        {"role": "system", "content": "You forecast with search tools."},
        {"role": "user", "content": "Will the measure pass by June?"},
    ],
    "completions": [
        # Searched twice, then answered on its own.
        [
            _call_turn("Look for polling first.", "measure polling", "c1"),
            _reply("c1", f"{TOOL_TEXT} one."),
            _call_turn("Now the clerk filings.", "clerk filings", "c2"),
            _reply("c2", f"{TOOL_TEXT} two."),
            _answer("The counts lean yes.", "0.7"),
        ],
        # Searched, hit a ceiling, and answered behind the final-answer nudge.
        [
            _call_turn("Search the vote date.", "vote date", "c3"),
            _reply("c3", f"{TOOL_TEXT} three."),
            {"role": "user", "content": NUDGE},
            _answer("Unclear; hedge.", "0.4"),
        ],
        # Answered without a tool.
        [_answer("Base rates say no.", "0.2")],
    ],
    "rewards": [-0.1, -0.6, -0.2],
    "tools": json.dumps(TOOLS),
    "reasoning_effort": "high",
}


@pytest.fixture(scope="module")
def tokenizer():
    tokenizer = load_cached_tokenizer(MUSE_GLIMMER_30B, revision=PINNED_REVISIONS[MUSE_GLIMMER_30B])
    tokenizer.chat_template = TEMPLATE.read_text()
    return tokenizer


@pytest.fixture(scope="module")
def batch(tokenizer):
    rendered = offline_script.render_offline_grpo_row(
        json.loads(json.dumps(ROW)), tokenizer, tools_field="tools", reasoning_effort_field="reasoning_effort"
    )
    columns = tokenize_offline_grpo_rows(
        {key: [value] for key, value in rendered.items()},
        [0],
        processing_class=tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        advantage_method="centered",
        best_completion_emphasis=1.0,
        eos_token_ids=frozenset({tokenizer.eos_token_id}),
    )
    rows = [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]
    return rows, OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id or 0)(rows)


def _texts(tokenizer, row: dict, keep: int) -> str:
    ids = [
        token for token, mask in zip(row["completion_input_ids"], row[TOOL_MASK_COLUMN], strict=True) if mask == keep
    ]
    return tokenizer.decode(ids)


def test_masks_cover_assistant_turns_and_skip_tool_and_user_turns(tokenizer, batch):
    rows, _ = batch
    trained = [_texts(tokenizer, row, 1) for row in rows]
    skipped = [_texts(tokenizer, row, 0) for row in rows]
    for thought in ("Look for polling first.", "Now the clerk filings.", "The counts lean yes."):
        assert thought in trained[0]
    assert "clerk filings</atem:parameter>" in trained[0] and "<answer>0.7</answer>" in trained[0]
    assert "Search the vote date." in trained[1] and "<answer>0.4</answer>" in trained[1]
    assert TOOL_TEXT not in "".join(trained) and NUDGE not in trained[1]
    assert f"{TOOL_TEXT} one." in skipped[0] and f"{TOOL_TEXT} two." in skipped[0]
    assert f"{TOOL_TEXT} three." in skipped[1] and NUDGE in skipped[1]
    assert set(rows[2][TOOL_MASK_COLUMN]) == {1}


def test_every_assistant_turn_gets_a_gradient_and_no_tool_token_does(tokenizer, batch):
    rows, collated = batch
    advantages = collated["advantage"]
    assert torch.allclose(advantages, torch.tensor(ROW["rewards"]) - sum(ROW["rewards"]) / 3)
    logps = torch.full(collated["completion_input_ids"].shape, -1.0, requires_grad=True)
    per_token_loss, _ = offline_token_objective(logps, logps, advantages, policy_gradient_formulation="reinforce")
    mask = completion_loss_mask(collated)
    loss = offline_loss(per_token_loss, mask, collated["group_size"], loss_type="dr_grpo", max_completion_length=4096)
    loss.backward()
    grad = logps.grad
    for index, row in enumerate(rows):
        width = len(row["completion_input_ids"])
        tool_mask = torch.tensor(row[TOOL_MASK_COLUMN], dtype=torch.bool)
        assert torch.all(grad[index, :width][~tool_mask] == 0.0)
        assert torch.all(grad[index, width:] == 0.0)
        assert torch.all(grad[index, :width][tool_mask] != 0.0)
    # The searching episodes' tool-call turns (before their first tool reply) and final answers (after their last
    # reply or nudge) both train, at their episode's advantage.
    for index in (0, 1):
        tool_mask = rows[index][TOOL_MASK_COLUMN]
        # The rendered ``<|start|>assistant`` opener belongs to the template, not to the model's turn.
        first_trained = tool_mask.index(1)
        first_skip = tool_mask.index(0, first_trained)
        last_skip = len(tool_mask) - 1 - tool_mask[::-1].index(0)
        assert last_skip + 1 < len(tool_mask)
        assert torch.all(grad[index, first_trained:first_skip] != 0.0) and grad[index, last_skip + 1] != 0.0
        assert torch.sign(grad[index, first_trained]) == -torch.sign(advantages[index])


def test_context_parallel_refuses_tool_tokens(batch):
    rows, _ = batch
    with pytest.raises(ValueError, match="context parallelism"):
        OfflineGRPOCPDataCollatorWithPadding(cp_size=2)(rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
