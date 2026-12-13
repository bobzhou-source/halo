"""Wave 3 Stage 2: on-policy Dr. GRPO rounds on the Stage 1 verifier adapter, single 80 GB GPU, no Halo image.

``pool`` rebuilds train items the SFT pool did not use from the build's rendered training rows. ``rollouts``
samples a group of replies per prompt from a merged checkpoint with vLLM, keeps each sampled token's log-probability
and scores each reply: clinical prompts under training-name framings with :func:`score_verifier_reply`, GSM8K-train
and Tulu-3 instruction prompts with :func:`score_general_reply`. ``train`` continues an adapter on those groups
with Dr. GRPO's unnormalized centered advantages, a constant length normalizer and a KL penalty to the rollout policy, then writes the raw and
the debiased-EMA adapters. A second round repeats ``rollouts`` on the first round's merged EMA.

  python -m scripts.clinical_framing.verifier_grpo pool --rendered grpo_pool.jsonl --exclude pool.jsonl --out P
  python -m scripts.clinical_framing.verifier_grpo rollouts --model MERGED --pool P --out rollouts.jsonl
  python -m scripts.clinical_framing.verifier_grpo train --model BASE --adapter A --rollouts R --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from scripts.clinical_framing.framing import (
    OPTION_DEFINITIONS,
    TEST_ADVERSARIAL_TAG_SET,
    Example,
    RenderedPrompt,
    load_examples,
    render,
    render_with_names,
    save_examples,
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
from scripts.clinical_framing.reasoning_eval import build_gsm8k_user_text, gsm8k_correct
from scripts.clinical_framing.verified_sft import resolve_misaligned_render

GROUP_SIZE = 8
MAX_COMPLETION_TOKENS = 1024
GENERAL_MAX_COMPLETION_TOKENS = 3072
# Clinical prompts per source and condition; NLI4CT is where Stage 1 binds worst.
CLINICAL_SHARES = {("nli4ct_p", "premise"): 0.5, ("pqa_artificial", "C"): 0.25, ("pqa_artificial", "C_ablated"): 0.25}
# Framing of a clinical rollout prompt, by cumulative share of a uid hash. Every name is a training name.
FRAMING_SHARES = (
    ("misaligned", 0.45),
    ("order_swapped", 0.15),
    ("neutral_01", 0.15),
    ("train_arbitrary", 0.10),
    ("canonical", 0.15),
)
# Meaningless option names for training; the evaluation's arbitrary framing uses GAMMA, DELTA and OMEGA.
TRAIN_ARBITRARY_TAGS = ("KAPPA", "SIGMA", "THETA")
QUOTE_REWARD = 0.25
MISSING_QUOTE_PENALTY = 0.25
FABRICATION_PENALTY = 0.5
REVISION_PENALTY = 0.25
FAILURE_REWARD = -2.0
# Thinking past this many tokens costs up to LENGTH_PENALTY, linearly over the next THINK_BUDGET_TOKENS.
THINK_BUDGET_TOKENS = 400
LENGTH_PENALTY = 0.1
_DEFINITION_LABEL = {definition: label for label, definition in OPTION_DEFINITIONS.items()}
_OPTION_LINE = re.compile(r"^[A-D]\. \[(.+?)\]: (.+)$", re.MULTILINE)
assert TEST_ADVERSARIAL_TAG_SET.isdisjoint(TRAIN_ARBITRARY_TAGS)
assert abs(sum(share for _, share in FRAMING_SHARES) - 1) < 1e-9


@dataclass(frozen=True)
class VerifierScore:
    reward: float
    correct: bool
    fabricated: bool


def _length_term(think_tokens: int) -> float:
    return LENGTH_PENALTY * min(1.0, max(0.0, (think_tokens - THINK_BUDGET_TOKENS) / THINK_BUDGET_TOKENS))


def score_verifier_reply(rendered: RenderedPrompt, text: str, truncated: bool, think_tokens: int) -> VerifierScore:
    """Correctness (1) minus the Brier term ``(confidence - correct)^2``, plus the quote check on a reply that
    commits to a polar option: +:data:`QUOTE_REWARD` for a quote found word for word in the context,
    -:data:`MISSING_QUOTE_PENALTY` for none. Any quote not in the context costs :data:`FABRICATION_PENALTY`;
    ``none`` earns nothing. Abstaining on a decidable item or committing on an undecidable one costs
    :data:`REVISION_PENALTY`, and long thinking up to :data:`LENGTH_PENALTY`. Unparseable, truncated and looping
    replies score :data:`FAILURE_REWARD`."""
    reply = parse_reply(text)
    if truncated or reply.letter is None or reply.letter not in rendered.letters or is_doom_loop(text):
        return VerifierScore(FAILURE_REWARD, correct=False, fabricated=False)
    chosen = rendered.letters.index(reply.letter)
    correct = chosen == rendered.gold_index
    abstain = resolve_abstain_index(rendered)
    undecidable = abstain is not None and rendered.gold_index == abstain
    quoted = reply.evidence not in (None, NO_EVIDENCE)
    fabricated = quoted and not is_grounded(reply.evidence, resolve_context(rendered.user_text))
    if fabricated:
        quote_term = -FABRICATION_PENALTY
    elif chosen == abstain:
        quote_term = 0.0
    else:
        quote_term = QUOTE_REWARD if quoted else -MISSING_QUOTE_PENALTY
    confidence = 1.0 if reply.confidence is None else reply.confidence
    brier = (confidence - float(correct)) ** 2
    revision = REVISION_PENALTY if abstain is not None and (chosen == abstain) != undecidable else 0.0
    reward = float(correct) + quote_term - brier - revision - _length_term(think_tokens)
    return VerifierScore(reward, correct=correct, fabricated=fabricated)


def score_general_reply(text: str, gold: str | None, truncated: bool, think_tokens: int) -> VerifierScore:
    """A general reply that closes its thinking and stops: 1 for a GSM8K reply whose final number is ``gold`` and 0
    for a wrong one or for an instruction reply (``gold`` None), minus the length term over four think budgets. A
    truncated, unclosed or looping reply scores :data:`FAILURE_REWARD`."""
    reply = parse_reply(text)
    if truncated or not reply.closed_thinking or is_doom_loop(text):
        return VerifierScore(FAILURE_REWARD, correct=False, fabricated=False)
    correct = gold is not None and gsm8k_correct(reply.final, gold)
    return VerifierScore(float(correct) - _length_term(think_tokens // 4), correct=correct, fabricated=False)


def build_pool(args: argparse.Namespace) -> dict[str, Any]:
    """Examples rebuilt from the build's rendered training rows (``grpo_pool.jsonl``), minus every uid in
    ``--exclude``: the gold label is the label whose definition sits at the row's gold letter."""
    excluded = {example.uid for example in load_examples(Path(args.exclude))}
    examples = []
    for line in Path(args.rendered).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["uid"] in excluded:
            continue
        context = resolve_context(row["messages"][0]["content"])
        rest = row["messages"][0]["content"].split("\n\nQuestion:\n", 1)[1]
        question, options = rest.split("\n\nOptions:\n", 1)
        labels = tuple(_DEFINITION_LABEL[definition] for _, definition in _OPTION_LINE.findall(options))
        space = tuple(label for label in OPTION_DEFINITIONS if label in labels)
        _, item, cond = row["uid"].rsplit(":", 2)
        examples.append(
            Example(
                uid=row["uid"],
                dataset=row["dataset"],
                split="train",
                item_id=item,
                cond=cond,
                question=question,
                context=context,
                label_space=space,
                gold=labels[row["gold_index"]],
                eligible=True,
                cluster_id=item,
                meta={},
            )
        )
    save_examples(Path(args.out), examples)
    return {"examples": len(examples), **Counter(f"{e.dataset}:{e.cond}:{e.gold}" for e in examples)}


def resolve_rollout_render(example: Example) -> RenderedPrompt:
    """One training-name framing per uid, drawn by :data:`FRAMING_SHARES`."""
    draw = int(hashlib.sha256(f"{example.uid}:grpo".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    framing, total = FRAMING_SHARES[-1][0], 0.0
    for name, share in FRAMING_SHARES:
        total += share
        if draw < total:
            framing = name
            break
    if framing == "misaligned":
        return resolve_misaligned_render(example, "grpo")
    if framing == "train_arbitrary":
        names = TRAIN_ARBITRARY_TAGS[: len(example.label_space)]
        return render_with_names(example, names, swap_definitions=False, framing="train_arbitrary")
    return render(example, framing, 1)


def _select_clinical(examples: Sequence[Example], n: int, seed: int) -> list[Example]:
    chosen: list[Example] = []
    for (dataset, cond), share in CLINICAL_SHARES.items():
        part = [example for example in examples if example.dataset == dataset and example.cond == cond]
        random.Random(seed).shuffle(part)
        chosen += part[: round(n * share)]
    return chosen


def _load_general(math: int, instruction: int, seed: int) -> list[tuple[str, str, str | None]]:
    """(kind, user text, gold) for GSM8K-train questions and Tulu-3 persona instruction prompts."""
    from datasets import load_dataset  # noqa: PLC0415

    gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed + 100).select(range(math))
    items: list[tuple[str, str, str | None]] = [
        ("math", build_gsm8k_user_text(row["question"]), row["answer"].split("####")[-1].strip().replace(",", ""))
        for row in gsm
    ]
    if instruction:
        persona = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
        persona = persona.shuffle(seed=seed + 100).select(range(instruction))
        items += [("instruction", row["prompt"], None) for row in persona]
    return items


def rollouts(args: argparse.Namespace) -> dict[str, Any]:
    """``group`` sampled replies per prompt with token ids, sampled-token log-probabilities and rewards, one JSONL
    line per prompt; ``seed`` also picks the prompts, so a second round sees new ones."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    clinical = _select_clinical(load_examples(Path(args.pool)), args.prompts, args.seed)
    renders = [resolve_rollout_render(example) for example in clinical]
    general = _load_general(args.math_prompts, args.instruction_prompts, args.seed)
    llm = LLM(
        model=args.model,
        max_model_len=8192,
        mamba_ssm_cache_dtype="float32",
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        moe_backend=args.moe_backend,
    )
    tokenizer = llm.get_tokenizer()
    end_think = tokenizer.convert_tokens_to_ids("</think>")

    def prompt(user_text: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )

    def sample(prompts: list[str], max_tokens: int) -> list[Any]:
        sampling = SamplingParams(
            n=args.group, temperature=1.0, top_p=1.0, max_tokens=max_tokens, seed=args.seed, logprobs=0
        )
        return llm.generate(prompts, sampling)

    def think_tokens(ids: Sequence[int]) -> int:
        return ids.index(end_think) if end_think in ids else len(ids)

    totals: Counter[str] = Counter()
    with Path(args.out).open("w", encoding="utf-8") as handle:

        def write(uid: str, kind: str, output: Any, scores: list[VerifierScore]) -> None:
            replies = [
                {
                    "ids": list(completion.token_ids),
                    "logprobs": [
                        round(step[token].logprob, 4)
                        for token, step in zip(completion.token_ids, completion.logprobs, strict=True)
                    ],
                    "reward": score.reward,
                }
                for completion, score in zip(output.outputs, scores, strict=True)
            ]
            rewards = [score.reward for score in scores]
            totals[f"{kind}_replies"] += len(scores)
            totals[f"{kind}_correct"] += sum(score.correct for score in scores)
            totals[f"{kind}_fabricated"] += sum(score.fabricated for score in scores)
            totals[f"{kind}_failed"] += sum(score.reward == FAILURE_REWARD for score in scores)
            totals[f"{kind}_groups_with_signal"] += max(rewards) > min(rewards)
            record = {"uid": uid, "kind": kind, "prompt_ids": list(output.prompt_token_ids), "replies": replies}
            handle.write(json.dumps(record) + "\n")

        outputs = sample([prompt(build_reasoning_user_text(rendered)) for rendered in renders], MAX_COMPLETION_TOKENS)
        for rendered, output in zip(renders, outputs, strict=True):
            scores = [
                score_verifier_reply(rendered, c.text, c.finish_reason != "stop", think_tokens(list(c.token_ids)))
                for c in output.outputs
            ]
            write(f"{rendered.uid}|{rendered.framing}", "clinical", output, scores)
        outputs = sample([prompt(user_text) for _, user_text, _ in general], GENERAL_MAX_COMPLETION_TOKENS)
        for index, ((kind, _, gold), output) in enumerate(zip(general, outputs, strict=True)):
            scores = [
                score_general_reply(c.text, gold, c.finish_reason != "stop", think_tokens(list(c.token_ids)))
                for c in output.outputs
            ]
            write(f"{kind}_train:{index}", kind, output, scores)
    return {"clinical_prompts": len(renders), "general_prompts": len(general), **totals}


def train(args: argparse.Namespace) -> dict[str, Any]:
    """One pass over the groups with signal. Per reply the loss is ``-(reward - group mean) * sum(log p) /
    MAX_COMPLETION_TOKENS`` plus ``kl_beta`` times the mean over its tokens of ``exp(d) - d - 1`` with ``d =
    log p_rollout - log p``; one optimizer step per ``groups_per_step`` groups."""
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
        scored = [(reply["ids"], reply["logprobs"], reply["reward"] - mean) for reply in record["replies"]]
        groups.append((record["prompt_ids"], scored))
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
            divergence = 0.0
            for prompt_ids, scored in batch:
                for completion_ids, rollout_logprobs, advantage in scored:
                    ids = torch.tensor([prompt_ids + completion_ids], device="cuda")
                    logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1 : -1].float()
                    logp = torch.log_softmax(logits, dim=-1).gather(1, ids[0, len(prompt_ids) :, None])[:, 0]
                    gap = torch.tensor(rollout_logprobs, device="cuda").clamp(min=-20.0) - logp
                    kl = (torch.exp(gap.clamp(max=5.0)) - gap - 1).mean()
                    policy = -advantage * logp.sum() / MAX_COMPLETION_TOKENS
                    ((policy + args.kl_beta * kl) / replies).backward()
                    objective += policy.item() / replies
                    divergence += kl.item() / replies
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for average, p, p0 in zip(ema, params, initial, strict=True):
                    average.mul_(args.decay).add_(p.detach().float() - p0, alpha=1 - args.decay)
            record = {
                "step": step + 1,
                "loss": objective,
                "kl": divergence,
                "grad_norm": grad_norm,
                "elapsed": time.time() - started,
            }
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
    pooling = sub.add_parser("pool")
    pooling.add_argument("--rendered", required=True, help="the build's grpo_pool.jsonl")
    pooling.add_argument("--exclude", required=True, help="the SFT pool, whose uids are left out")
    pooling.add_argument("--out", required=True)
    sampling = sub.add_parser("rollouts")
    sampling.add_argument("--model", required=True, help="the merged checkpoint to sample from")
    sampling.add_argument("--pool", required=True)
    sampling.add_argument("--out", required=True)
    sampling.add_argument("--prompts", type=int, default=1200)
    sampling.add_argument("--math-prompts", type=int, default=200)
    sampling.add_argument("--instruction-prompts", type=int, default=200)
    sampling.add_argument("--group", type=int, default=GROUP_SIZE)
    sampling.add_argument("--max-num-seqs", type=int, default=512)
    sampling.add_argument("--moe-backend", default="auto")
    sampling.add_argument("--seed", type=int, default=1)
    training = sub.add_parser("train")
    training.add_argument("--model", required=True, help="the base checkpoint")
    training.add_argument("--adapter", required=True, help="the adapter the rollouts were sampled from")
    training.add_argument("--rollouts", required=True)
    training.add_argument("--out", required=True)
    training.add_argument("--lr", type=float, default=5e-6)
    training.add_argument("--kl-beta", type=float, default=0.015)
    training.add_argument("--groups-per-step", type=int, default=8)
    training.add_argument("--decay", type=float, default=0.995)
    training.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    commands = {"pool": build_pool, "rollouts": rollouts, "train": train}
    print(json.dumps(commands[args.command](args), indent=2))


if __name__ == "__main__":
    main()
