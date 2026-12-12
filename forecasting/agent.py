"""Forecast episodes with the archive tools, and the multi-turn rollouts offline GRPO trains on.

``python -m forecasting.agent --data ARCHIVE --split train --out TRAJECTORIES --train-out ROWS --permuted-out ROWS``
samples G episodes per question on a local vLLM server, then G continuations of one episode's tool history. Each
training row's completions are single assistant turns, so no tool output is ever a trained token: a decision group
(the first turn after the question) and a final-answer group (the turn after a fixed tool history).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forecasting import generate, prompts, rewards, scoring, search_env
from forecasting.news_archive import NewsArchive

logger = logging.getLogger(__name__)

# Bounds the longest episode: 8 tool replies of at most ~1,300 tokens and five turns of max_tokens.
EPISODE_MODEL_LEN = 32768
MAX_CALLS = 2 * search_env.MAX_TOOL_TURNS
# A final-answer group branches after this many tool-using turns at most, and only while the continuation still
# holds a tool turn and this many calls, so its completions choose between searching on and answering.
BRANCH_TURNS = 2
BRANCH_MIN_CALLS = 2
# A forced turn that writes no probability (it tries to call a tool as text) is sampled again this many times.
FORCED_RETRIES = 2
TOOLS_JSON = json.dumps(search_env.TOOLS)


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
    """Turns from ``messages`` until one answers without a tool call. After ``tool_turns`` turns that called tools,
    or ``calls`` calls, a :data:`prompts.FINAL_NUDGE` user turn asks for the answer with ``tool_choice`` "none".

    Returns the final turn's ``content``, ``reasoning_content``, ``finish_reason`` and ``prompt_tokens``;
    ``completion_tokens`` and ``reasoning_tokens`` summed over turns (``None`` where the server counts none); the
    appended ``messages``; per-turn ``turns``; the ``tool_calls`` count and wall ``seconds``.
    """
    started = time.monotonic()
    hosted = bool(sampling.api_key)
    new: list[dict[str, Any]] = []
    turns: list[dict[str, Any]] = []
    calls_made = 0
    retries = 0
    while True:
        forced = sum(bool(turn["calls"]) for turn in turns) >= tool_turns or calls_made >= calls
        if forced:
            new.append({"role": "user", "content": prompts.FINAL_NUDGE})
        record = generate.chat_completion(
            base_url,
            model=model,
            messages=[_wire(message, hosted) for message in (*messages, *new)],
            seed=seed if not turns else generate.sample_seed(str(seed), len(turns)),
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            max_tokens=sampling.max_tokens,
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
        for call_id, call in zip(ids, requested, strict=True):
            if calls_made < calls:
                output = search_env.run_tool(archive, call["name"], call["arguments"])
            else:
                output = "Error: the tool call budget is spent; answer with what you have."
            calls_made += 1
            new.append({"role": "tool", "tool_call_id": call_id, "name": call["name"], "content": output})
        rounds_left = tool_turns - sum(bool(turn["calls"]) for turn in turns)
        new[-1]["content"] += "\n\n" + prompts.budget_line(rounds_left, calls - calls_made)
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
        "forced_retries": retries,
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


def branch_point(episode: dict[str, Any]) -> tuple[list[dict[str, Any]], int, int] | None:
    """Where a mid-episode group starts in ``episode``: its messages through the tool replies of its first or second
    tool-using turn, the latest that leaves a tool turn and :data:`BRANCH_MIN_CALLS` calls, with the tool turns and
    calls left. ``None`` when no such point exists."""
    cuts = []
    calls = 0
    for index, message in enumerate(episode["messages"]):
        if message["role"] == "assistant" and message.get("tool_calls"):
            calls += len(message["tool_calls"])
            end = index + 1
            while end < len(episode["messages"]) and episode["messages"][end]["role"] == "tool":
                end += 1
            cuts.append((end, calls))
    for turns_used in range(min(BRANCH_TURNS, len(cuts)), 0, -1):
        end, used = cuts[turns_used - 1]
        tool_turns, calls_left = search_env.MAX_TOOL_TURNS - turns_used, MAX_CALLS - used
        if tool_turns >= 1 and calls_left >= BRANCH_MIN_CALLS:
            return episode["messages"][:end], tool_turns, calls_left
    return None


def first_answer_turn(episode: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The user nudge that opens ``episode`` (if any) and its first assistant turn."""
    head = [message for message in episode["messages"][:1] if message["role"] == "user"]
    return head, episode["messages"][len(head)]


def _primary(episode: dict[str, Any], label: int) -> float:
    return scoring.paper_log_reward(scoring.extract_probability(episode["content"]), label)


def _reward(episode: dict[str, Any], label: int, prior_calls: int) -> float:
    return rewards.search_reward(
        scoring.extract_probability(episode["content"]),
        label,
        forced=episode["forced"],
        total_calls=prior_calls + episode["tool_calls"],
    )


def training_rows(
    trajectories: list[dict[str, Any]], shuffle_outcomes_seed: int | None = None, max_prompt_tokens: int = 0
) -> list[dict[str, Any]]:
    """Offline-GRPO rows from :func:`sample_trajectories` records: per question a decision group and, where an
    episode reached a :func:`branch_point`, a mid-episode group. Each reward is :func:`rewards.search_reward` of the
    whole trajectory; ``shuffle_outcomes_seed`` permutes the labels across questions first. A group whose prompt
    passes a nonzero ``max_prompt_tokens`` is left out, as the trainer would cut its prompt."""
    labels = [generate.coerce_label(item["label"]) for item in trajectories]
    if shuffle_outcomes_seed is not None:
        labels = rewards.permute_labels(labels, shuffle_outcomes_seed)
    rows = []
    for item, label in zip(trajectories, labels, strict=True):
        groups = [(item["prompt"], item["decision"], 0)]
        if item["branch"] is not None:
            groups.append(
                (item["prompt"] + item["branch"]["prefix"], item["branch"]["episodes"], item["branch"]["calls"])
            )
        for prompt, episodes, prior_calls in groups:
            if max_prompt_tokens and episodes[0]["turns"][0]["prompt_tokens"] > max_prompt_tokens:
                continue
            heads, completions = zip(*(first_answer_turn(episode) for episode in episodes), strict=True)
            rows.append(
                {
                    "prompt": [*prompt, *heads[0]],
                    "completions": [[completion] for completion in completions],
                    "rewards": [_reward(episode, label, prior_calls) for episode in episodes],
                    "reasoning_effort": item["reasoning_effort"],
                    "tools": TOOLS_JSON,
                }
            )
    return rows


def _episode_jobs(
    items: list[dict[str, Any]], model: str, completions: int, run_seed: int, offset: int
) -> list[dict[str, Any]]:
    return [
        {
            "key": f"{item['id']}\n{index}",
            "messages": item["messages"],
            "model": model,
            "archive": item["archive"],
            "seed": generate.request_seed(item["id"], offset + index, run_seed, per_sample=True),
            **item.get("budget", {}),
        }
        for item in items
        for index in range(completions)
    ]


def _group(results: dict[str, dict[str, Any]], item_id: str, completions: int) -> list[dict[str, Any]] | None:
    episodes = [results.get(f"{item_id}\n{index}") for index in range(completions)]
    return None if None in episodes else episodes


def sample_trajectories(args: argparse.Namespace) -> dict[str, Any]:
    """Serve the model, sample decision episodes then branch continuations, and write the trajectories file plus the
    main and permuted training rows. Returns the run stats."""
    rows = generate.select_split(generate.read_jsonl(args.data), args.split)
    rows = rows[: args.limit] if args.limit else rows
    effort = args.reasoning_effort
    news = NewsArchive(args.news_db) if args.news_db else None
    items = [
        {
            "id": row["id"],
            "label": generate.coerce_label(row["label"]),
            "messages": generate.validate_messages(
                prompts.build_search_messages(row, search_env.MAX_TOOL_TURNS), row["id"]
            ),
            "archive": search_env.build_archive(row, news),
        }
        for row in rows
    ]
    tokenizer = generate.load_tokenizer(args.model, args.revision, args.template)
    generate.render_probe(tokenizer)
    adapter = generate.resolve_adapter(args.adapter) if args.adapter else ""
    model = args.lora_name if adapter else args.served_model_name
    command = generate.build_serve_command(
        model=args.model,
        revision=args.revision,
        template=str(args.template),
        served_model_name=args.served_model_name,
        port=args.port,
        max_model_len=EPISODE_MODEL_LEN,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        loras={args.lora_name: adapter} if adapter else None,
    )
    sampling = Sampling(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        reasoning_effort=effort,
        timeout=args.request_timeout,
    )
    deadline = time.monotonic() + args.max_generation_seconds
    boot_started = time.monotonic()
    with generate.VllmServer(
        command, port=args.port, log_path=args.out.with_suffix(".vllm.log"), boot_timeout=args.boot_timeout
    ) as server:
        boot_seconds = time.monotonic() - boot_started
        started = time.monotonic()
        decisions, errors = complete_episodes(
            server.base_url,
            _episode_jobs(items, model, args.completions, args.run_seed, 0),
            workers=args.workers,
            deadline=started + (deadline - started) * args.decision_share,
            sampling=sampling,
        )
        decision_seconds = time.monotonic() - started
        branched = []
        for item in items:
            group = _group(decisions, item["id"], args.completions)
            point = next((p for p in map(branch_point, group or []) if p is not None), None)
            item["decision"] = group
            item["branch_point"] = point
            if group is not None and point is not None:
                prefix, tool_turns, calls = point
                branched.append(
                    {
                        **item,
                        "messages": item["messages"] + prefix,
                        "budget": {"tool_turns": tool_turns, "calls": calls},
                    }
                )
        continuations, branch_errors = complete_episodes(
            server.base_url,
            _episode_jobs(branched, model, args.completions, args.run_seed, args.completions),
            workers=args.workers,
            deadline=deadline,
            sampling=sampling,
        )
        generation_seconds = time.monotonic() - started
    trajectories = []
    for item in items:
        if item["decision"] is None:
            continue
        branch = None
        episodes = _group(continuations, item["id"], args.completions) if item["branch_point"] else None
        if episodes is not None:
            prefix, _tool_turns, calls = item["branch_point"]
            branch = {"prefix": prefix, "calls": MAX_CALLS - calls, "episodes": episodes}
        trajectories.append(
            {
                "id": item["id"],
                "label": item["label"],
                "prompt": item["messages"],
                "reasoning_effort": effort,
                "decision": item["decision"],
                "branch": branch,
            }
        )
    if len(trajectories) * 2 < len(items):
        raise RuntimeError(f"only {len(trajectories)} of {len(items)} questions completed:\n" + "\n".join(errors[:8]))
    generate.write_jsonl(args.out, trajectories)
    main_rows = training_rows(trajectories, max_prompt_tokens=args.max_prompt_tokens)
    generate.write_jsonl(args.train_out, main_rows)
    generate.write_jsonl(args.permuted_out, training_rows(trajectories, args.shuffle_seed, args.max_prompt_tokens))
    stats = rollout_summary(trajectories)
    stats.update(
        {
            "questions": len(items),
            "adapter": adapter,
            "completions": args.completions,
            "train_rows": len(main_rows),
            "boot_seconds": round(boot_seconds, 1),
            "decision_seconds": round(decision_seconds, 1),
            "generation_seconds": round(generation_seconds, 1),
            "errors": (errors + branch_errors)[:20],
        }
    )
    stats_path = args.stats or args.out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(stats) + "\n")
    return stats


def rollout_summary(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    """Decision-episode tool use, tokens, malformed answers and log score, and the branch counts."""
    episodes = [(episode, item["label"]) for item in trajectories for episode in item["decision"]]
    branches = [item["branch"] for item in trajectories if item["branch"] is not None]
    tokens = [episode["completion_tokens"] for episode, _ in episodes]
    return {
        "decision_episodes": len(episodes),
        "tool_calls_mean": sum(episode["tool_calls"] for episode, _ in episodes) / len(episodes),
        "no_tool_rate": sum(not episode["tool_calls"] for episode, _ in episodes) / len(episodes),
        "forced_rate": sum(episode["forced"] for episode, _ in episodes) / len(episodes),
        "completion_tokens": generate.percentiles([float(value) for value in tokens]),
        "completion_tokens_total": sum(tokens),
        "malformed_rate": sum(scoring.extract_probability(episode["content"]) is None for episode, _ in episodes)
        / len(episodes),
        "log_score_mean": sum(_primary(episode, label) for episode, label in episodes) / len(episodes),
        "groups": len(trajectories) + len(branches),
        "branches": len(branches),
        "branch_prompt_tokens": generate.percentiles(
            [float(episode["turns"][0]["prompt_tokens"]) for branch in branches for episode in branch["episodes"]]
        )
        if branches
        else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Rollout sampling options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--permuted-out", type=Path, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--max-prompt-tokens", type=int, default=0, help="leave out longer groups (0: keep all)")
    parser.add_argument("--completions", type=int, default=generate.DEFAULT_COMPLETIONS)
    parser.add_argument("--max-tokens", type=int, default=generate.DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=generate.DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=generate.DEFAULT_TOP_P)
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--model", default=generate.MODEL_ID)
    parser.add_argument("--revision", default=generate.MODEL_REVISION)
    parser.add_argument("--template", type=Path, default=generate.CHAT_TEMPLATE)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--news-db", type=Path, help="also search this CC-NEWS archive before each due date")
    parser.add_argument("--served-model-name", default=generate.MODEL_ID)
    parser.add_argument("--lora-name", default=generate.LORA_NAME)
    parser.add_argument("--reasoning-effort", default=prompts.REASONING_EFFORT)
    parser.add_argument("--max-generation-seconds", type=float, default=3600)
    parser.add_argument("--decision-share", type=float, default=0.7, help="of the generation time, for decisions")
    parser.add_argument("--boot-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.completions < 2 or args.max_tokens < 1 or args.workers < 1 or not 0 < args.decision_share < 1:
        parser.error("--completions must be >= 2, --max-tokens and --workers >= 1, --decision-share in (0, 1)")
    return args


def main(argv: list[str] | None = None) -> None:
    """Sample multi-turn rollouts and write their training rows."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sample_trajectories(parse_args(argv))


if __name__ == "__main__":
    main()
