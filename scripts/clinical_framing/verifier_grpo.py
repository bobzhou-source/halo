"""Wave 3 Stage 2: one round of Dr. GRPO on the Stage 1 verifier adapter, single 80 GB GPU, no Halo image.

``rollouts`` samples a group of replies per training-pool prompt from the merged Stage 1 model with vLLM and scores
each with :func:`score_verifier_reply`; ``train`` continues the Stage 1 adapter on those groups with Dr. GRPO's
unnormalized advantages (reward minus the group mean) and a constant length normalizer, then writes the raw and
the debiased-EMA adapters.

  python -m scripts.clinical_framing.verifier_grpo rollouts --model MERGED --pool pool.jsonl --out rollouts.jsonl
  python -m scripts.clinical_framing.verifier_grpo train --model BASE --adapter S1 --rollouts R --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from scripts.clinical_framing.framing import (
    TRAIN_ABSTAIN_TAGS,
    TRAIN_POLAR_PAIRS,
    Example,
    RenderedPrompt,
    load_examples,
    render,
    render_with_names,
    resolve_train_framing,
)
from scripts.clinical_framing.reasoning import (
    NO_EVIDENCE,
    build_reasoning_user_text,
    is_doom_loop,
    is_grounded,
    parse_reply,
    resolve_abstain_index,
    resolve_context,
)

GROUP_SIZE = 8
MAX_COMPLETION_TOKENS = 1024
# Training-name definition swaps among the rollout prompts; the rest take a binding-invariant training framing.
DEFINITION_SWAP_SHARE = 0.35
QUOTE_REWARD = 0.5
FABRICATION_PENALTY = 1.0
REVISION_PENALTY = 0.25
FAILURE_REWARD = -2.0


@dataclass(frozen=True)
class VerifierScore:
    reward: float
    correct: bool
    fabricated: bool


def score_verifier_reply(rendered: RenderedPrompt, text: str, truncated: bool) -> VerifierScore:
    """Correctness (1), the quote check (+:data:`QUOTE_REWARD` for an exact grounded quote on an item the context
    decides, -:data:`FABRICATION_PENALTY` for a quote not in the context; ``none`` earns nothing, so it is never a
    shortcut), minus the Brier term
    ``(confidence - correct)^2``, minus :data:`REVISION_PENALTY` for abstaining when the context decides the item or
    committing when it does not. Unparseable, truncated and looping replies score :data:`FAILURE_REWARD`."""
    reply = parse_reply(text)
    if truncated or reply.letter is None or reply.letter not in rendered.letters or is_doom_loop(text):
        return VerifierScore(FAILURE_REWARD, correct=False, fabricated=False)
    chosen = rendered.letters.index(reply.letter)
    correct = chosen == rendered.gold_index
    abstain = resolve_abstain_index(rendered)
    undecidable = abstain is not None and rendered.gold_index == abstain
    context = resolve_context(rendered.user_text)
    quoted = reply.evidence not in (None, NO_EVIDENCE)
    fabricated = quoted and not is_grounded(reply.evidence, context)
    quote_term = -FABRICATION_PENALTY if fabricated else QUOTE_REWARD if quoted and not undecidable else 0.0
    confidence = 1.0 if reply.confidence is None else reply.confidence
    brier = (confidence - float(correct)) ** 2
    revision = 0.0
    if abstain is not None and (chosen == abstain) != undecidable:
        revision = REVISION_PENALTY
    return VerifierScore(float(correct) + quote_term - brier - revision, correct=correct, fabricated=fabricated)


def _rollout_render(example: Example) -> RenderedPrompt:
    rank = int(hashlib.sha256(f"{example.uid}:grpo".encode()).hexdigest()[:16], 16)
    if rank / 0xFFFFFFFFFFFFFFFF < DEFINITION_SWAP_SHARE:
        rng = random.Random(rank)
        names = list(rng.choice(TRAIN_POLAR_PAIRS))
        if len(example.label_space) == 3:
            names.append(rng.choice(TRAIN_ABSTAIN_TAGS))
        return render_with_names(example, names, swap_definitions=True, framing="train_definition_swapped")
    return render(example, resolve_train_framing(example.uid, "binding_invariant", 1), 1)


def rollouts(args: argparse.Namespace) -> dict[str, Any]:
    """``group`` sampled replies per pool prompt, each with its score, one JSONL line per prompt."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    examples = load_examples(Path(args.pool))
    random.Random(args.seed).shuffle(examples)
    examples = examples[: args.prompts]
    renders = [_rollout_render(example) for example in examples]
    llm = LLM(
        model=args.model,
        max_model_len=8192,
        mamba_ssm_cache_dtype="float32",
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        moe_backend=args.moe_backend,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": build_reasoning_user_text(rendered)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for rendered in renders
    ]
    sampling = SamplingParams(
        n=args.group, temperature=1.0, top_p=1.0, max_tokens=MAX_COMPLETION_TOKENS, seed=args.seed
    )
    outputs = llm.generate(prompts, sampling)
    totals = {"replies": 0, "correct": 0, "fabricated": 0, "groups_with_signal": 0}
    with Path(args.out).open("w", encoding="utf-8") as handle:
        for rendered, output in zip(renders, outputs, strict=True):
            replies = []
            for completion in output.outputs:
                score = score_verifier_reply(rendered, completion.text, completion.finish_reason != "stop")
                replies.append({"text": completion.text, "ids": list(completion.token_ids), "reward": score.reward})
                totals["replies"] += 1
                totals["correct"] += score.correct
                totals["fabricated"] += score.fabricated
            rewards = [reply["reward"] for reply in replies]
            totals["groups_with_signal"] += max(rewards) > min(rewards)
            record = {
                "uid": rendered.uid,
                "framing": rendered.framing,
                "prompt_ids": list(output.prompt_token_ids),
                "replies": replies,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"prompts": len(renders), **totals}


def rescore(args: argparse.Namespace) -> dict[str, Any]:
    """Rewrite each reply's reward in a rollouts file with the current :func:`score_verifier_reply`."""
    renders = {example.uid: _rollout_render(example) for example in load_examples(Path(args.pool))}
    records = [json.loads(line) for line in Path(args.rollouts).read_text(encoding="utf-8").splitlines()]
    signal = 0
    for record in records:
        rendered = renders[record["uid"]]
        for reply in record["replies"]:
            truncated = len(reply["ids"]) >= MAX_COMPLETION_TOKENS
            reply["reward"] = score_verifier_reply(rendered, reply["text"], truncated).reward
        rewards = [reply["reward"] for reply in record["replies"]]
        signal += max(rewards) > min(rewards)
    Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return {"prompts": len(records), "groups_with_signal": signal}


def train(args: argparse.Namespace) -> dict[str, Any]:
    """One pass over the groups with signal: per reply, ``-(reward - group mean) * sum(log p) /
    MAX_COMPLETION_TOKENS``; one optimizer step per ``groups_per_step`` groups. The Stage 1 adapter is the start."""
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    groups = []
    for line in Path(args.rollouts).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        rewards = [reply["reward"] for reply in record["replies"]]
        if max(rewards) == min(rewards):
            continue
        mean = sum(rewards) / len(rewards)
        groups.append((record["prompt_ids"], [(reply["ids"], reply["reward"] - mean) for reply in record["replies"]]))
    random.Random(args.seed).shuffle(groups)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().float().clone() for p in params]
    ema = [torch.zeros_like(p) for p in initial]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps = math.ceil(len(groups) / args.groups_per_step)
    model.train()
    started = time.time()
    with (out / "train_log.jsonl").open("a", encoding="utf-8") as log:
        for step in range(steps):
            batch = groups[step * args.groups_per_step : (step + 1) * args.groups_per_step]
            replies = sum(len(group[1]) for group in batch)
            objective = 0.0
            for prompt_ids, scored in batch:
                for completion_ids, advantage in scored:
                    if advantage == 0.0:
                        continue
                    ids = torch.tensor([prompt_ids + completion_ids], device="cuda")
                    logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1 : -1].float()
                    logp = torch.log_softmax(logits, dim=-1).gather(1, ids[0, len(prompt_ids) :, None]).sum()
                    loss = -advantage * logp / MAX_COMPLETION_TOKENS / replies
                    loss.backward()
                    objective += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for average, p, p0 in zip(ema, params, initial, strict=True):
                    average.mul_(args.decay).add_(p.detach().float() - p0, alpha=1 - args.decay)
            record = {"step": step + 1, "loss": objective, "grad_norm": grad_norm, "elapsed": time.time() - started}
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
    model.save_pretrained(out / "adapter_raw")
    with torch.no_grad():
        for average, p, p0 in zip(ema, params, initial, strict=True):
            p.copy_((p0 + average / (1 - args.decay**steps)).to(p.dtype))
    model.save_pretrained(out / "adapter_ema")
    summary = {"groups": len(groups), "steps": steps, "seconds": time.time() - started}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sampling = sub.add_parser("rollouts")
    sampling.add_argument("--model", required=True, help="the merged Stage 1 checkpoint")
    sampling.add_argument("--pool", required=True)
    sampling.add_argument("--out", required=True)
    sampling.add_argument("--prompts", type=int, default=1200)
    sampling.add_argument("--group", type=int, default=GROUP_SIZE)
    sampling.add_argument("--max-num-seqs", type=int, default=512)
    sampling.add_argument("--moe-backend", default="auto")
    sampling.add_argument("--seed", type=int, default=1)
    rescoring = sub.add_parser("rescore")
    rescoring.add_argument("--pool", required=True)
    rescoring.add_argument("--rollouts", required=True)
    rescoring.add_argument("--out", required=True)
    training = sub.add_parser("train")
    training.add_argument("--model", required=True, help="the base checkpoint")
    training.add_argument("--adapter", required=True, help="the Stage 1 adapter to continue")
    training.add_argument("--rollouts", required=True)
    training.add_argument("--out", required=True)
    training.add_argument("--lr", type=float, default=1e-5)
    training.add_argument("--groups-per-step", type=int, default=8)
    training.add_argument("--decay", type=float, default=0.995)
    training.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    commands = {"rollouts": rollouts, "rescore": rescore, "train": train}
    print(json.dumps(commands[args.command](args), indent=2))


if __name__ == "__main__":
    main()
