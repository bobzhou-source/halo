"""Offline-GRPO rows from thinking-on clinical evidence replies.

Tied rewards are dropped. Hard and other groups are kept, and efficiency groups
only up to their share of the kept total.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scripts.clinical_framing.framing import LETTERS, RESPONSE_INSTRUCTION, RenderedPrompt
from scripts.clinical_framing.readout import build_llm, resolve_thinking_prompt_token_ids
from scripts.clinical_framing.reasoning import (
    END_THINK,
    ReplyScore,
    parse_reply,
    resolve_group_rewards,
    resolve_reasoning_user_text,
    score_reply,
)

_OPTION_LINE = re.compile(r"^([A-D])\. \[(.+?)\]: (.+)$")
_KIND_NAMES = ("hard", "efficiency", "other", "tied")
# Slack for a binary share that lands on an integer count, far below the gap to the next group.
_SHARE_SLACK = 1e-6


@dataclass(frozen=True)
class SampledReply:
    """One completion after the thinking-on prefix, its think length, and whether sampling hit the token cap."""

    text: str
    think_tokens: int
    truncated: bool


def parse_option_lines(user_text: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Letters, names and definitions from the ``A. [NAME]: definition`` lines."""
    marker = "\nOptions:\n"
    start = user_text.rfind(marker)
    if start < 0:
        raise ValueError("user text has no Options block")
    block, separator, _rest = user_text[start + len(marker) :].partition("\n\n")
    if not separator or block == "":
        raise ValueError("user text options block is empty")
    letters: list[str] = []
    names: list[str] = []
    definitions: list[str] = []
    for line in block.split("\n"):
        match = _OPTION_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"option line {line!r} is not 'A. [NAME]: definition'")
        letters.append(match.group(1))
        names.append(match.group(2))
        definitions.append(match.group(3))
    if tuple(letters) != LETTERS[: len(letters)]:
        raise ValueError(f"option letters {letters} are not a prefix of A B C D")
    return tuple(letters), tuple(names), tuple(definitions)


def rebuild_rendered_prompt(row: Mapping[str, Any]) -> RenderedPrompt:
    """A ``RenderedPrompt`` from a pool row, with names and definitions read from its option lines."""
    messages = row["messages"]
    if (
        len(messages) != 1
        or messages[0].get("role") != "user"
        or not isinstance(messages[0].get("content"), str)
        or messages[0]["content"] == ""
    ):
        raise ValueError(f"{row.get('uid', '')} messages must be one non-empty user turn")
    user_text = messages[0]["content"]
    uid = row["uid"]
    if not isinstance(uid, str) or not isinstance(row["dataset"], str) or not isinstance(row["framing"], str):
        raise ValueError(f"{uid} uid, dataset and framing must be strings")
    if not user_text.endswith(RESPONSE_INSTRUCTION):
        raise ValueError(f"{uid} does not end with the one-letter instruction")
    letters, names, definitions = parse_option_lines(user_text)
    raw_letters = row["letters"]
    if isinstance(raw_letters, str) or tuple(raw_letters) != letters:
        raise ValueError(f"{uid} letters do not match the option lines")
    gold_index = row["gold_index"]
    if isinstance(gold_index, bool) or not isinstance(gold_index, int) or not 0 <= gold_index < len(letters):
        raise ValueError(f"{uid} gold_index is outside the option lines")
    return RenderedPrompt(
        uid=uid,
        dataset=row["dataset"],
        framing=row["framing"],
        user_text=user_text,
        letters=letters,
        names=names,
        definitions=definitions,
        gold_index=gold_index,
    )


def select_prompt_rows(rows: Sequence[Mapping[str, Any]], n: int, seed: int) -> list[Mapping[str, Any]]:
    """The first ``n`` rows in order of ``sha256(f"{uid}:{seed}")``. ``n`` above the pool returns every row."""
    if n < 0:
        raise ValueError("prompts must be non-negative")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    ordered = sorted(rows, key=lambda row: hashlib.sha256(f"{row['uid']}:{seed}".encode()).hexdigest())
    return list(ordered[:n])


def classify_group(scores: Sequence[ReplyScore], rewards: Sequence[float]) -> str:
    """``tied`` when rewards do not differ, else ``hard``, ``efficiency`` or ``other``.

    ``hard``: correctness or grounding varies. ``efficiency``: every reply is top tier. Anything else
    untied, such as every reply wrong with rewards that differ, is ``other``. A single reply is tied.
    """
    if len(scores) != len(rewards):
        raise ValueError("one reward per reply")
    if len(rewards) < 2 or all(reward == rewards[0] for reward in rewards):
        return "tied"
    correct = [score.correct for score in scores]
    grounded = [score.grounded for score in scores]
    if len(set(correct)) > 1 or len(set(grounded)) > 1:
        return "hard"
    if all(score.top_tier for score in scores):
        return "efficiency"
    return "other"


def _efficiency_count(n_base: int, n_available: int, share: float) -> int:
    kept = 0
    for candidate in range(1, n_available + 1):
        if (n_base + candidate) * share + _SHARE_SLACK < candidate:
            break
        kept = candidate
    return kept


def select_group_indices(
    scores: Sequence[Sequence[ReplyScore]],
    rewards: Sequence[Sequence[float]],
    *,
    efficiency_share: float,
    max_groups: int,
) -> list[int]:
    """Indices to keep, in input order.

    Tied rewards are dropped. Hard and other groups are kept, then the earliest efficiency groups up to
    ``efficiency_share`` of that total. ``max_groups`` above 0 caps the total with hard groups first.
    """
    if len(scores) != len(rewards):
        raise ValueError("one reward list per group")
    if not 0.0 <= efficiency_share <= 1.0:
        raise ValueError("efficiency_share must be in [0, 1]")
    if max_groups < 0:
        raise ValueError("max_groups must be non-negative")
    kinds = [
        classify_group(group_scores, group_rewards)
        for group_scores, group_rewards in zip(scores, rewards, strict=True)
    ]
    hard = [index for index, kind in enumerate(kinds) if kind == "hard"]
    other = [index for index, kind in enumerate(kinds) if kind == "other"]
    efficiency = [index for index, kind in enumerate(kinds) if kind == "efficiency"]
    n_efficiency = _efficiency_count(len(hard) + len(other), len(efficiency), efficiency_share)
    chosen = [*hard, *other, *efficiency[:n_efficiency]]
    if max_groups > 0:
        chosen = chosen[:max_groups]
    return sorted(chosen)


def _rate(flags: Sequence[bool]) -> float | None:
    if not flags:
        return None
    return sum(flags) / len(flags)


def _token_stats(values: Sequence[int]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p95": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
    }


def _range_stats(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "min": float(array.min()), "max": float(array.max())}


def _count_kinds(kinds: Sequence[str]) -> dict[str, int]:
    return {name: sum(kind == name for kind in kinds) for name in _KIND_NAMES}


def _summary(
    *,
    n_pool: int,
    n_prompts: int,
    correct: Sequence[bool],
    grounded: Sequence[bool],
    failed: Sequence[bool],
    truncated: Sequence[bool],
    name_override: Sequence[bool],
    think_tokens: Sequence[int],
    rewards: Sequence[float],
    kinds: Sequence[str],
    kept_kinds: Sequence[str],
    generation_seconds: float,
    output_tokens: int,
) -> dict[str, Any]:
    if generation_seconds < 0.0 or output_tokens < 0:
        raise ValueError("generation timing must be non-negative")
    correct_think = [tokens for tokens, flag in zip(think_tokens, correct, strict=True) if flag]
    kept_counts = _count_kinds(kept_kinds)
    return {
        "n_pool": n_pool,
        "n_prompts": n_prompts,
        "n_replies": len(correct),
        "accuracy": _rate(correct),
        "grounded_rate": _rate(grounded),
        "failure_rate": _rate(failed),
        "truncation_rate": _rate(truncated),
        "name_override_rate": _rate(name_override),
        "think_tokens": {"all": _token_stats(think_tokens), "correct": _token_stats(correct_think)},
        "reward": _range_stats(rewards),
        "kinds": _count_kinds(kinds),
        "kept": {
            "hard": kept_counts["hard"],
            "efficiency": kept_counts["efficiency"],
            "other": kept_counts["other"],
            "total": len(kept_kinds),
        },
        "generation_seconds": generation_seconds,
        "output_tokens": output_tokens,
        "output_tokens_per_second": None if generation_seconds == 0.0 else output_tokens / generation_seconds,
    }


def _rollout_row(
    rendered: RenderedPrompt,
    replies: Sequence[SampledReply],
    rewards: Sequence[float],
    kind: str,
) -> dict[str, Any]:
    if kind not in ("hard", "efficiency", "other"):
        raise ValueError(f"kept group kind {kind}")
    return {
        "prompt": [{"role": "user", "content": resolve_reasoning_user_text(rendered.user_text)}],
        "completions": [[{"role": "assistant", "content": reply.text}] for reply in replies],
        "rewards": [float(reward) for reward in rewards],
        "uid": rendered.uid,
        "dataset": rendered.dataset,
        "framing": rendered.framing,
        "kind": kind,
    }


def assemble_reasoning_rollouts(
    rendered_prompts: Sequence[RenderedPrompt],
    replies: Sequence[Sequence[SampledReply]],
    *,
    efficiency_share: float,
    max_groups: int,
    generation_seconds: float,
    output_tokens: int,
    n_pool: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score every reply, keep groups, and build the offline-GRPO rows plus the summary of all replies."""
    if len(rendered_prompts) != len(replies):
        raise ValueError("one reply group per prompt")
    correct: list[bool] = []
    grounded: list[bool] = []
    failed: list[bool] = []
    truncated: list[bool] = []
    name_override: list[bool] = []
    think_tokens: list[int] = []
    all_rewards: list[float] = []
    scored: list[list[ReplyScore]] = []
    group_rewards: list[list[float]] = []
    for rendered, group in zip(rendered_prompts, replies, strict=True):
        if not group:
            raise ValueError(f"{rendered.uid} has no replies")
        scores: list[ReplyScore] = []
        thinks: list[int] = []
        for reply in group:
            score = score_reply(rendered, parse_reply(reply.text), reply.truncated)
            scores.append(score)
            thinks.append(reply.think_tokens)
            correct.append(score.correct)
            grounded.append(score.grounded)
            failed.append(score.failed)
            truncated.append(reply.truncated)
            name_override.append(score.name_override)
            think_tokens.append(reply.think_tokens)
        rewards = resolve_group_rewards(scores, thinks)
        scored.append(scores)
        group_rewards.append(rewards)
        all_rewards.extend(rewards)
    kinds = [
        classify_group(group_scores, rewards) for group_scores, rewards in zip(scored, group_rewards, strict=True)
    ]
    kept = select_group_indices(scored, group_rewards, efficiency_share=efficiency_share, max_groups=max_groups)
    rows = [
        _rollout_row(rendered_prompts[index], replies[index], group_rewards[index], kinds[index]) for index in kept
    ]
    summary = _summary(
        n_pool=n_pool,
        n_prompts=len(rendered_prompts),
        correct=correct,
        grounded=grounded,
        failed=failed,
        truncated=truncated,
        name_override=name_override,
        think_tokens=think_tokens,
        rewards=all_rewards,
        kinds=kinds,
        kept_kinds=[kinds[index] for index in kept],
        generation_seconds=generation_seconds,
        output_tokens=output_tokens,
    )
    return rows, summary


def _think_length(token_ids: Sequence[int], end_think_id: int) -> int:
    for index, token_id in enumerate(token_ids):
        if token_id == end_think_id:
            return index
    return len(token_ids)


def _end_think_token_id(tokenizer: Any) -> int:
    encoded = tokenizer.encode(END_THINK, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    token_ids = [encoded] if isinstance(encoded, int) else list(encoded)
    if len(token_ids) != 1 or isinstance(token_ids[0], list):
        raise ValueError(f"{END_THINK} encodes to {len(token_ids)} tokens, not one")
    return int(token_ids[0])


def _prompt_token_ids(tokenizer: Any, rendered: RenderedPrompt, limit: int) -> list[int]:
    token_ids = resolve_thinking_prompt_token_ids(tokenizer, resolve_reasoning_user_text(rendered.user_text))
    if len(token_ids) >= limit:
        raise ValueError(
            f"{rendered.uid} prompt of {len(token_ids)} tokens leaves no room within max_model_len {limit}"
        )
    return token_ids


def _sample(
    llm: Any,
    token_rows: Sequence[Sequence[int]],
    end_think_id: int,
    *,
    samples: int,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> tuple[list[list[SampledReply]], int]:
    from vllm import SamplingParams  # noqa: PLC0415

    params = SamplingParams(n=samples, temperature=temperature, max_tokens=max_tokens, seed=seed)
    outputs = llm.generate([{"prompt_token_ids": list(ids)} for ids in token_rows], params, use_tqdm=False)
    if len(outputs) != len(token_rows):
        raise ValueError("generate returned a different number of outputs than prompts")
    groups: list[list[SampledReply]] = []
    output_tokens = 0
    for output in outputs:
        completions = output.outputs
        if len(completions) != samples:
            raise ValueError(f"expected {samples} samples, got {len(completions)}")
        group: list[SampledReply] = []
        for completion in completions:
            raw_ids = completion.token_ids
            if raw_ids is None or not isinstance(completion.text, str):
                raise ValueError("a completion has no text or token ids")
            token_ids = [int(token_id) for token_id in raw_ids]
            output_tokens += len(token_ids)
            group.append(
                SampledReply(
                    text=completion.text,
                    think_tokens=_think_length(token_ids, end_think_id),
                    truncated=completion.finish_reason == "length",
                )
            )
        groups.append(group)
    return groups, output_tokens


def _reject_repository_output(path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    resolved = path.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError("refusing to write inside the repository")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m scripts.clinical_framing.reasoning_rollouts")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=1200)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--efficiency-share",
        type=float,
        default=0.3,
        help="maximum fraction of the kept groups that are efficiency groups",
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        default=0,
        help="cap on kept groups, hard first; 0 keeps all",
    )
    return parser.parse_args(argv)


def _validate(args: argparse.Namespace) -> None:
    if args.prompts < 0:
        raise ValueError("prompts must be non-negative")
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    if args.max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if args.max_model_len < 2:
        raise ValueError("max_model_len must leave room for the prompt and one token")
    if not math.isfinite(args.temperature) or args.temperature < 0.0:
        raise ValueError("temperature must be non-negative")
    if not 0.0 <= args.efficiency_share <= 1.0:
        raise ValueError("efficiency_share must be in [0, 1]")
    if args.max_groups < 0:
        raise ValueError("max_groups must be non-negative")


def _load_pool(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError("missing grpo pool")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("uid", "dataset", "framing", "messages", "letters", "gold_index"):
                if key not in row:
                    raise ValueError(f"pool row {line_number} is missing {key}")
            rows.append(row)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _stamp(summary: dict[str, Any], args: argparse.Namespace, wall_seconds: float) -> None:
    summary["wall_seconds"] = wall_seconds
    summary["model"] = args.model
    summary["seed"] = args.seed
    summary["prompt_limit"] = args.prompts
    summary["samples"] = args.samples
    summary["temperature"] = args.temperature
    summary["max_tokens"] = args.max_tokens
    summary["max_model_len"] = args.max_model_len
    summary["efficiency_share"] = args.efficiency_share
    summary["max_groups"] = args.max_groups


def _empty_summary(n_pool: int) -> dict[str, Any]:
    return _summary(
        n_pool=n_pool,
        n_prompts=0,
        correct=[],
        grounded=[],
        failed=[],
        truncated=[],
        name_override=[],
        think_tokens=[],
        rewards=[],
        kinds=[],
        kept_kinds=[],
        generation_seconds=0.0,
        output_tokens=0,
    )


def main(argv: list[str] | None = None) -> None:
    """Sample reasoning replies for a hashed slice of the pool and write the kept GRPO rows."""
    args = _parse_args(argv)
    _reject_repository_output(args.out)
    _validate(args)
    started = time.perf_counter()
    pool = _load_pool(args.data / "grpo_pool.jsonl")
    chosen = select_prompt_rows(pool, args.prompts, args.seed)
    rendered = [rebuild_rendered_prompt(row) for row in chosen]
    if not rendered:
        rows: list[dict[str, Any]] = []
        summary = _empty_summary(len(pool))
    else:
        llm = build_llm(args.model, args.max_model_len, prefix_caching=True)
        tokenizer = llm.get_tokenizer()
        limit = int(llm.model_config.max_model_len)
        end_think_id = _end_think_token_id(tokenizer)
        token_rows = [_prompt_token_ids(tokenizer, prompt, limit) for prompt in rendered]
        generated_at = time.perf_counter()
        groups, output_tokens = _sample(
            llm,
            token_rows,
            end_think_id,
            samples=args.samples,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        generation_seconds = time.perf_counter() - generated_at
        rows, summary = assemble_reasoning_rollouts(
            rendered,
            groups,
            efficiency_share=args.efficiency_share,
            max_groups=args.max_groups,
            generation_seconds=generation_seconds,
            output_tokens=output_tokens,
            n_pool=len(pool),
        )
    _stamp(summary, args, time.perf_counter() - started)
    _write_jsonl(args.out, rows)
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"kept {summary['kept']['total']} / {summary['n_prompts']} groups "
        f"({summary['kept']['hard']} hard, {summary['kept']['other']} other, "
        f"{summary['kept']['efficiency']} efficiency) -> {args.out}"
    )


if __name__ == "__main__":
    main()
