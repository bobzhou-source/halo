"""Forecast episodes with the archive tools: the model searches and reads until it answers on its own, and only a
safety ceiling (tool turns, calls, or the context window) makes it answer."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from forecasting import generate, prompts, scoring, search_env

EPISODE_MODEL_LEN = 32768
# Safety ceilings, not a research budget: the prompts state no limit, and an episode that reaches one is forced to
# answer (and its reward pays the forced cost).
MAX_CALLS = 32
# A turn whose prompt would reach this many tokens is forced to answer, leaving room for its own output.
CONTEXT_STOP_TOKENS = 26000
# Tool output is counted at this many characters per token when estimating the next prompt; English runs near four.
CHARS_PER_TOKEN = 3
# Room kept between a forced turn's prompt plus output and the model length, for the nudge and template tokens.
CONTEXT_MARGIN = 256
# The least output a forced turn gets; tool replies that would leave it less are withheld.
FORCED_MIN_TOKENS = 1024
# A forced turn that writes no probability (it tries to call a tool as text) is sampled again this many times.
FORCED_RETRIES = 2
TOOLS_JSON = json.dumps(search_env.TOOLS)
STOPS = ("voluntary", "turns", "calls", "context")


@dataclass(frozen=True)
class Sampling:
    """Request settings shared by every turn of every episode. ``api_key`` selects a hosted API."""

    temperature: float
    top_p: float
    max_tokens: int
    reasoning_effort: str
    timeout: float
    api_key: str = ""
    attempts: int = 3


def _wire(message: dict[str, Any], hosted: bool) -> dict[str, Any]:
    """The message as sent: a hosted API gets no ``reasoning_content``, which only the local template renders."""
    if hosted and "reasoning_content" in message:
        return {key: value for key, value in message.items() if key != "reasoning_content"}
    return message


def run_episode(
    base_url: str,
    *,
    model: str,
    messages: list[dict[str, Any]],
    archive: search_env.SearchArchive,
    seed: int,
    sampling: Sampling,
    tool_turns: int = search_env.MAX_TOOL_TURNS,
    calls: int = MAX_CALLS,
) -> dict[str, Any]:
    """Turns from ``messages`` until one answers without a tool call. Once ``tool_turns`` turns called tools,
    ``calls`` calls ran, or the next prompt would reach :data:`CONTEXT_STOP_TOKENS`, a :data:`prompts.FINAL_NUDGE`
    user turn asks for the answer with ``tool_choice`` "none" and an output budget that fits the model length.

    Returns the final turn's ``content``, ``reasoning_content``, ``finish_reason`` and ``prompt_tokens``;
    ``completion_tokens`` and ``reasoning_tokens`` summed over turns (``None`` where the server counts none); the
    appended ``messages``; per-turn ``turns``; the ``tool_calls`` count; ``stop`` (one of :data:`STOPS`, ``forced``
    unless voluntary); ``context_tokens``, the final prompt plus output; and wall ``seconds``.
    """
    started = time.monotonic()
    hosted = bool(sampling.api_key)
    new: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    calls_made = 0
    retries = 0
    # The next prompt's size: the last turn's prompt and output, plus the tool replies appended since.
    next_prompt = 0
    while True:
        stop = (
            "turns"
            if sum(bool(turn["calls"]) for turn in turns) >= tool_turns
            else "calls"
            if calls_made >= calls
            else "context"
            if next_prompt >= CONTEXT_STOP_TOKENS
            else "voluntary"
        )
        forced = stop != "voluntary"
        max_tokens = sampling.max_tokens
        if forced:
            new.append({"role": "user", "content": prompts.FINAL_NUDGE})
            max_tokens = min(max_tokens, EPISODE_MODEL_LEN - next_prompt - CONTEXT_MARGIN)
        record = generate.chat_completion(
            base_url,
            model=model,
            messages=[_wire(message, hosted) for message in (*messages, *new)],
            seed=seed if not turns else generate.sample_seed(str(seed), len(turns)),
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            max_tokens=max_tokens,
            reasoning_effort=sampling.reasoning_effort,
            timeout=sampling.timeout,
            api_key=sampling.api_key,
            attempts=sampling.attempts,
            tools=search_env.TOOLS,
            tool_choice="none" if forced else "auto",
        )
        requested = [] if forced else record["tool_calls"]
        retry = forced and retries < FORCED_RETRIES and scoring.extract_probability(record["content"]) is None
        turns.append(
            {
                "prompt_tokens": record["prompt_tokens"],
                "completion_tokens": record["completion_tokens"],
                "reasoning_tokens": record["reasoning_tokens"],
                "finish_reason": record["finish_reason"],
                "calls": [call["name"] for call in requested],
                "retry": retry,
            }
        )
        if retry:
            retries += 1
            new.pop()
            continue
        if not requested:
            new.append(
                {"role": "assistant", "content": record["content"], "reasoning_content": record["reasoning_content"]}
            )
            break
        ids = [call["id"] or f"call_{len(turns)}_{index}" for index, call in enumerate(requested)]
        new.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": record["reasoning_content"],
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments"]},
                    }
                    for call_id, call in zip(ids, requested, strict=True)
                ],
            }
        )
        outputs = []
        for call in requested:
            if calls_made < calls:
                outputs.append(search_env.run_tool(archive, call["name"], call["arguments"]))
            else:
                outputs.append("Error: no more tool calls are available; answer with what you have.")
            calls_made += 1
        next_prompt = record["prompt_tokens"] + record["completion_tokens"]
        replies = sum(len(output) for output in outputs) // CHARS_PER_TOKEN
        if next_prompt + replies > EPISODE_MODEL_LEN - CONTEXT_MARGIN - FORCED_MIN_TOKENS:
            # Replies this long would leave no room for the forced answer: withhold them, and answer next.
            outputs = ["Error: this reply would overflow the context window; answer with what you have."] * len(
                outputs
            )
            next_prompt = max(next_prompt, CONTEXT_STOP_TOKENS)
        else:
            next_prompt += replies
        for call_id, call, output in zip(ids, requested, outputs, strict=True):
            new.append({"role": "tool", "tool_call_id": call_id, "name": call["name"], "content": output})
    counted = [turn["reasoning_tokens"] for turn in turns]
    return {
        "content": record["content"],
        "reasoning_content": record["reasoning_content"],
        "finish_reason": record["finish_reason"],
        "prompt_tokens": record["prompt_tokens"],
        "completion_tokens": sum(turn["completion_tokens"] for turn in turns),
        "reasoning_tokens": None if None in counted else sum(counted),
        "tool_calls": calls_made,
        "forced": forced,
        "stop": stop,
        "forced_retries": retries,
        "context_tokens": record["prompt_tokens"] + record["completion_tokens"],
        "turns": turns,
        "messages": new,
        "seconds": round(time.monotonic() - started, 3),
    }


def complete_episodes(
    base_url: str, jobs: list[dict[str, Any]], *, workers: int, deadline: float, sampling: Sampling
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """One episode per job (``key``, ``model``, ``messages``, ``archive``, ``seed``, and optionally the remaining
    ``tool_turns`` and ``calls``) until ``deadline``. Returns episodes by key and error strings."""

    def work(job: dict[str, Any]) -> dict[str, Any]:
        return run_episode(
            base_url,
            model=job["model"],
            messages=job["messages"],
            archive=job["archive"],
            seed=job["seed"],
            sampling=sampling,
            tool_turns=job.get("tool_turns", search_env.MAX_TOOL_TURNS),
            calls=job.get("calls", MAX_CALLS),
        )

    return generate.run_jobs(jobs, work, workers=workers, deadline=deadline)
