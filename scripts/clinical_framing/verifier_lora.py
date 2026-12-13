"""Wave 3 off-image tooling for a single 80 GB GPU (Colab H100, Colby A100): light LoRA SFT of Nemotron 3.5
Lightning with a debiased Polyak EMA of the adapter, self-distilled general replay rows, and the adapter merge
the vLLM evaluation loads. Plain transformers + PEFT; the Halo image is not needed.

  python -m scripts.clinical_framing.verifier_lora replay --model M --out replay.jsonl     # vLLM env
  python -m scripts.clinical_framing.verifier_lora train --model M --data a.jsonl,b.jsonl --out DIR
  python -m scripts.clinical_framing.verifier_lora merge --model M --adapter DIR/adapter_ema --out MERGED
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from scripts.clinical_framing.evaluate import build_mmlu_user_text
from scripts.clinical_framing.framing import LETTERS

ASSISTANT_PREFIX = "<|im_start|>assistant\n"
# Mamba out_proj is fused into the scan kernel, which PEFT refuses to wrap; experts stay frozen (a light adapter).
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj")
LOSS_SCALE_TOKENS = 2000.0
REPLAY_THINKING_SHARE = 0.8
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def _tokenize_rows(tokenizer: Any, paths: Sequence[Path]) -> list[tuple[list[int], list[int]]]:
    """(input ids, labels) per chat row; the loss covers the assistant turn from its first token after the role."""
    rows: list[tuple[list[int], list[int]]] = []
    for path in paths:
        for line in path.open(encoding="utf-8"):
            messages = json.loads(line)["messages"]
            prompt = tokenizer.apply_chat_template(messages[:1], tokenize=False) + ASSISTANT_PREFIX
            full = tokenizer.apply_chat_template(messages, tokenize=False)
            if not full.startswith(prompt):
                raise ValueError("the chat template does not render the user turn as a prefix of the row")
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            full_ids = tokenizer(full, add_special_tokens=False).input_ids
            if full_ids[: len(prompt_ids)] != prompt_ids:
                raise ValueError("prompt tokens are not a prefix of the row's tokens")
            rows.append((full_ids, [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]))
    return rows


def train(args: argparse.Namespace) -> dict[str, Any]:
    """LoRA SFT, one sequence per micro-step, token-mean loss per optimizer step. Writes ``adapter_raw`` (last step)
    and ``adapter_ema``: the initial adapter plus the debiased EMA of its updates, ``decay`` per optimizer step."""
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=not args.no_kernels
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.0,
        target_modules=list(LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    rows = _tokenize_rows(tokenizer, [Path(p) for p in args.data.split(",")])
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().float().clone() for p in params]
    ema = [torch.zeros_like(p) for p in initial]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    steps = math.ceil(len(rows) / args.accum)
    warmup = max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))
    )
    order = list(range(len(rows)))
    rng.shuffle(order)
    model.train()
    started = time.time()
    step = 0
    loss_sum = 0.0
    tokens = 0
    with (out / "train_log.jsonl").open("a", encoding="utf-8") as log:
        for position, index in enumerate(order):
            ids, labels = rows[index]
            loss = model(
                input_ids=torch.tensor([ids], device="cuda"), labels=torch.tensor([labels], device="cuda")
            ).loss
            count = sum(1 for label in labels if label != -100)
            (loss * count / LOSS_SCALE_TOKENS).backward()
            loss_sum += loss.item() * count
            tokens += count
            if (position + 1) % args.accum and position + 1 != len(order):
                continue
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(LOSS_SCALE_TOKENS / tokens)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            with torch.no_grad():
                for average, p, p0 in zip(ema, params, initial, strict=True):
                    average.mul_(args.decay).add_(p.detach().float() - p0, alpha=1 - args.decay)
            record = {
                "step": step,
                "loss": loss_sum / tokens,
                "grad_norm": grad_norm,
                "lr": scheduler.get_last_lr()[0],
                "elapsed": time.time() - started,
                "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
            loss_sum = 0.0
            tokens = 0
    model.save_pretrained(out / "adapter_raw")
    with torch.no_grad():
        for average, p, p0 in zip(ema, params, initial, strict=True):
            p.copy_((p0 + average / (1 - args.decay**step)).to(p.dtype))
    model.save_pretrained(out / "adapter_ema")
    summary = {"rows": len(rows), "steps": step, "seconds": time.time() - started}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def merge(args: argparse.Namespace) -> dict[str, Any]:
    """Fold the adapter into the base weights on CPU and copy the base repo's non-weight files beside them."""
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    out = Path(args.out)
    model.save_pretrained(out, max_shard_size="5GB")
    for path in Path(args.model).iterdir():
        weights = path.suffix == ".safetensors" or path.name.endswith(".index.json")
        if path.is_file() and not weights and not (out / path.name).exists():
            shutil.copy(path, out / path.name)
    return {"merged": str(out)}


def _gsm8k_correct(text: str, gold: str) -> bool:
    numbers = _NUMBER.findall(text.split("</think>")[-1])
    return bool(numbers) and numbers[-1].replace(",", "").rstrip(".") == gold


def _mcq_correct(text: str, gold: str) -> bool:
    final = text.split("</think>")[-1].strip()
    return final[:1] == gold and (len(final) == 1 or not final[1].isalnum())


def _replay_items(kinds: Sequence[str], per_source: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset  # noqa: PLC0415

    items: list[dict[str, Any]] = []
    if "gsm8k" in kinds:
        gsm = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=seed).select(range(per_source))
        items += [
            {
                "kind": "gsm8k",
                "prompt": row["question"],
                "gold": row["answer"].split("####")[-1].strip().replace(",", ""),
            }
            for row in gsm
        ]
    if "instruction" in kinds:
        persona = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
        items += [
            {"kind": "instruction", "prompt": row["prompt"], "gold": None}
            for row in persona.shuffle(seed=seed).select(range(per_source))
        ]
    if "mcq" in kinds:
        # MMLU's auxiliary_train split (ARC, MCTest, OpenBookQA, RACE): no MMLU test question.
        auxiliary = load_dataset("cais/mmlu", "auxiliary_train", split="train").shuffle(seed=seed)
        for row in auxiliary:
            row = row.get("train", row)
            if len(row["choices"]) != 4 or len(row["question"]) > 1500:
                continue
            prompt = build_mmlu_user_text(row["question"], row["choices"])
            items.append({"kind": "mcq", "prompt": prompt, "gold": LETTERS[int(row["answer"])]})
            if sum(item["kind"] == "mcq" for item in items) == per_source:
                break
    return items


def replay(args: argparse.Namespace) -> dict[str, Any]:
    """The base model's own replies to GSM8K-train, Tulu-3 persona instruction and MMLU auxiliary-train prompts
    (never GSM8K test, IFEval or MMLU test prompts), thinking on for :data:`REPLAY_THINKING_SHARE` of rows;
    truncated, unclosed and wrong GSM8K or multiple-choice replies drop."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    rng = random.Random(args.seed)
    items = _replay_items(args.kinds.split(","), args.per_source, args.seed)
    for item in items:
        item["thinking"] = rng.random() < REPLAY_THINKING_SHARE
    llm = LLM(
        model=args.model,
        max_model_len=10240,
        mamba_ssm_cache_dtype="float32",
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=True,
        moe_backend=args.moe_backend,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=item["thinking"],
        )
        for item in items
    ]
    outputs = llm.generate(prompts, SamplingParams(temperature=0.6, top_p=0.95, max_tokens=6144, seed=args.seed))
    checks = {"gsm8k": _gsm8k_correct, "mcq": _mcq_correct}
    kept = dict.fromkeys(args.kinds.split(","), 0)
    with Path(args.out).open("w", encoding="utf-8") as handle:
        for item, output in zip(items, outputs, strict=True):
            completion = output.outputs[0]
            closed = "</think>" in completion.text
            truncated = completion.finish_reason != "stop" or len(completion.token_ids) > args.max_reply_tokens
            if truncated or closed != item["thinking"]:
                continue
            reply = ("<think>\n" if item["thinking"] else "<think></think>") + completion.text
            if item["kind"] in checks and not checks[item["kind"]](completion.text, item["gold"]):
                continue
            kept[item["kind"]] += 1
            row = {
                "messages": [{"role": "user", "content": item["prompt"]}, {"role": "assistant", "content": reply}],
                "kind": item["kind"],
                "thinking": item["thinking"],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"kept": kept, "prompts": len(items)}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--model", required=True)
    training.add_argument("--data", required=True, help="comma-separated messages JSONL files")
    training.add_argument("--out", required=True)
    training.add_argument("--rank", type=int, default=16)
    training.add_argument("--lr", type=float, default=2e-4)
    training.add_argument("--accum", type=int, default=16)
    training.add_argument("--decay", type=float, default=0.995)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--no-kernels", action="store_true", help="skip Hub Mamba kernels (torch fallback)")
    merging = sub.add_parser("merge")
    merging.add_argument("--model", required=True)
    merging.add_argument("--adapter", required=True)
    merging.add_argument("--out", required=True)
    replaying = sub.add_parser("replay")
    replaying.add_argument("--model", required=True)
    replaying.add_argument("--out", required=True)
    replaying.add_argument("--kinds", default="gsm8k,instruction,mcq")
    replaying.add_argument("--per-source", type=int, default=900)
    replaying.add_argument("--max-reply-tokens", type=int, default=3500)
    replaying.add_argument("--max-num-seqs", type=int, default=512)
    replaying.add_argument("--seed", type=int, default=0)
    replaying.add_argument("--moe-backend", default="auto", help="vLLM MoE kernel, e.g. triton")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    commands = {"train": train, "merge": merge, "replay": replay}
    print(json.dumps(commands[args.command](args), indent=2))


if __name__ == "__main__":
    main()
