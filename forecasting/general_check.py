"""General-capability sanity check for the base model and an optional LoRA adapter.

Same vLLM path as forecasting eval: reasoning stays in reasoning_content, and the checkers
read only the final content. MMLU and GSM8K use a fixed prefix of the canonical test order.
The instruction set is 150 prompts with checkers implemented here, so the image needs no
lm_eval install. ``--probe-only`` records whether lm_eval and an IFEval checker module import.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_INSTRUCTION_WORDS = (
    "violet",
    "copper",
    "marble",
    "quartz",
    "linen",
    "cedar",
    "amber",
    "cobalt",
    "ivory",
    "sable",
    "olive",
    "crimson",
    "silver",
    "hazel",
    "indigo",
)
_ANSWER_LETTER = re.compile(r"<answer>\s*([ABCD])\s*</answer>", re.IGNORECASE)
_ANSWER_BODY = re.compile(r"<answer>\s*([^<]+?)\s*</answer>")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_PROBE_MODULES = {
    "lm_eval": ("lm_eval",),
    "ifeval": ("lm_eval.tasks.ifeval.instructions", "lm_eval.tasks.ifeval", "ifeval"),
    "datasets": ("datasets",),
    "numpy": ("numpy",),
    "transformers": ("transformers",),
    "openai": ("openai",),
    "scipy": ("scipy",),
    "vllm": ("vllm",),
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_root() -> Path:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


_ROOT = _ensure_root()


@functools.cache
def _generate() -> Any:
    return importlib.import_module("forecasting.generate")


@functools.cache
def _eval() -> Any:
    return importlib.import_module("forecasting.eval")


def probe_imports() -> dict[str, Any]:
    """Whether optional eval libraries import. A failure is recorded, not raised."""
    found: dict[str, Any] = {}
    for key, candidates in _PROBE_MODULES.items():
        error = "not tried"
        for name in candidates:
            error = _import_error(name)
            if error is None:
                found[key] = {"importable": True, "module": name}
                break
        else:
            found[key] = {"importable": False, "error": error}
    return found


def _import_error(name: str) -> str | None:
    try:
        importlib.import_module(name)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def instruction_items() -> list[dict[str, str]]:
    """150 prompts, 15 of each checker, with stable ids."""
    items: list[dict[str, str]] = []
    for index, word in enumerate(_INSTRUCTION_WORDS):
        items.extend(
            [
                {
                    "id": f"include-{index:02d}",
                    "kind": "include",
                    "argument": word,
                    "prompt": f"Write one sentence about a market that contains the exact word {word}.",
                },
                {
                    "id": f"forbid-{index:02d}",
                    "kind": "forbid",
                    "argument": word,
                    "prompt": f"Write one sentence about a market that does not contain the word {word}.",
                },
                {
                    "id": f"min-words-{index:02d}",
                    "kind": "min_words",
                    "argument": str(8 + index),
                    "prompt": f"Write a note of at least {8 + index} words about a coin flip.",
                },
                {
                    "id": f"max-words-{index:02d}",
                    "kind": "max_words",
                    "argument": str(12 + index),
                    "prompt": f"Reply in at most {12 + index} words: name a primary color.",
                },
                {
                    "id": f"startswith-{index:02d}",
                    "kind": "startswith",
                    "argument": "Answer:",
                    "prompt": "Start your final answer with the exact characters Answer: and then a color.",
                },
                {
                    "id": f"endswith-{index:02d}",
                    "kind": "endswith",
                    "argument": "THE END",
                    "prompt": "End your final answer with the exact characters THE END.",
                },
                {
                    "id": f"json-key-{index:02d}",
                    "kind": "json_key",
                    "argument": "probability",
                    "prompt": 'Reply with only a JSON object that has a key named "probability".',
                },
                {
                    "id": f"min-paragraphs-{index:02d}",
                    "kind": "min_paragraphs",
                    "argument": "2",
                    "prompt": "Write exactly two paragraphs, separated by a blank line, about rain.",
                },
                {
                    "id": f"contains-digit-{index:02d}",
                    "kind": "contains_digit",
                    "argument": "",
                    "prompt": "Name a year in digits.",
                },
                {
                    "id": f"no-comma-{index:02d}",
                    "kind": "no_comma",
                    "argument": "",
                    "prompt": "Write one sentence about a harbor. Do not use a comma.",
                },
            ]
        )
    ids = [item["id"] for item in items]
    if len(items) != 150 or len(set(ids)) != len(ids):
        raise RuntimeError(f"instruction set is {len(items)} rows with {len(set(ids))} ids, expected 150 unique")
    return items


def check_instruction(kind: str, argument: str, content: str) -> bool:
    """Whether ``content`` satisfies one checker. The reasoning channel is not consulted."""
    if kind == "include":
        return argument in content
    if kind == "forbid":
        return argument not in content
    if kind == "min_words":
        return len(content.split()) >= int(argument)
    if kind == "max_words":
        return len(content.split()) <= int(argument)
    if kind == "startswith":
        return content.lstrip().startswith(argument)
    if kind == "endswith":
        return content.rstrip().endswith(argument)
    if kind == "json_key":
        try:
            value = json.loads(content.strip())
        except json.JSONDecodeError:
            return False
        return isinstance(value, dict) and argument in value
    if kind == "min_paragraphs":
        parts = [part for part in re.split(r"\n\s*\n", content.strip()) if part.strip()]
        return len(parts) >= int(argument)
    if kind == "contains_digit":
        return any(character.isdigit() for character in content)
    if kind == "no_comma":
        return "," not in content
    raise ValueError(f"unknown instruction kind {kind!r}")


def mmlu_gold(answer: object) -> str:
    """The gold letter. An int is an index into ABCD; a letter is used as itself."""
    if isinstance(answer, bool) or answer is None:
        raise ValueError(f"MMLU answer must be 0-3 or A-D, got {answer!r}")
    if isinstance(answer, int):
        if answer not in range(4):
            raise ValueError(f"MMLU answer index must be 0-3, got {answer}")
        return "ABCD"[answer]
    text = str(answer).strip().upper()
    if text in {"A", "B", "C", "D"}:
        return text
    if text in {"0", "1", "2", "3"}:
        return "ABCD"[int(text)]
    raise ValueError(f"MMLU answer must be 0-3 or A-D, got {answer!r}")


def mmlu_correct(content: str, answer: object) -> bool:
    """True when the last ``<answer>`` letter matches the gold. No tag is wrong."""
    found = _ANSWER_LETTER.findall(content)
    if not found:
        return False
    return found[-1].upper() == mmlu_gold(answer)


def gsm_correct(content: str, answer: str) -> bool:
    """True when the last number inside ``<answer>`` equals the number after ``####``."""
    tagged = _ANSWER_BODY.findall(content)
    if not tagged:
        return False
    predicted = _NUMBER.findall(tagged[-1].replace(",", ""))
    gold_text = answer.split("####")[-1] if "####" in answer else answer
    gold = _NUMBER.findall(gold_text.replace(",", ""))
    if not predicted or not gold:
        return False
    return float(predicted[-1]) == float(gold[-1])


def _percentile(ordered: list[float], quantile: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def accuracy_difference(
    base: list[bool], trained: list[bool], *, n_resamples: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Paired item bootstrap of trained accuracy minus base accuracy."""
    if len(base) != len(trained) or not base:
        raise ValueError("accuracy lists must be the same non-zero length")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError(f"n_resamples must be a positive int, got {n_resamples!r}")
    count = len(base)
    point = (sum(trained) - sum(base)) / count
    rng = random.Random(seed)
    draws = []
    for _resample in range(n_resamples):
        base_hits = 0
        trained_hits = 0
        for _item in range(count):
            index = rng.randrange(count)
            base_hits += base[index]
            trained_hits += trained[index]
        draws.append((trained_hits - base_hits) / count)
    ordered = sorted(draws)
    return {
        "point": point,
        "ci95": [_percentile(ordered, 0.025), _percentile(ordered, 0.975)],
        "n": count,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def mmlu_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """One multiple-choice user turn. The letter goes in the final channel's answer tag."""
    choices = row.get("choices")
    if not isinstance(choices, list) or len(choices) < 4:
        raise ValueError(f"MMLU row {row.get('id', row.get('question', ''))!r} needs four choices")
    lines = [str(row["question"]), ""]
    for letter, choice in zip("ABCD", choices, strict=False):
        lines.append(f"{letter}. {choice}")
    lines.append("")
    lines.append("End your final answer with the letter of the correct choice inside <answer></answer>.")
    return [{"role": "user", "content": "\n".join(lines)}]


def gsm_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """One grade-school question. The final number goes in the answer tag."""
    return [
        {
            "role": "user",
            "content": (
                f"{row['question']}\n\n"
                "Put the final number in <answer></answer> in your final answer, with no thousands separators."
            ),
        }
    ]


def instruction_messages(item: dict[str, str]) -> list[dict[str, str]]:
    """The instruction, judged later on the final channel only."""
    return [{"role": "user", "content": item["prompt"]}]


def _task_report(correct: list[bool], trained: list[bool] | None) -> dict[str, Any]:
    report: dict[str, Any] = {"n": len(correct), "base_accuracy": sum(correct) / len(correct) if correct else None}
    if trained is not None:
        report["trained_accuracy"] = sum(trained) / len(trained)
        report["difference"] = accuracy_difference(correct, trained)
    return report


def run_check(args: argparse.Namespace) -> dict[str, Any]:
    """Probe imports, score the fixed subsets, and write metrics JSON."""
    imports = probe_imports()
    if args.probe_only:
        sys.stdout.write(json.dumps(imports) + "\n")
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "imports.json").write_text(json.dumps(imports, indent=2) + "\n", encoding="utf-8")
        return {"imports": imports}
    _eval().reject_repo_output(args.out)
    tasks = _load_tasks(args)
    generate = _generate()
    effort = args.reasoning_effort or generate.default_reasoning_effort()
    template = args.template or (_ROOT / generate.CHAT_TEMPLATE)
    tokenizer = generate.load_tokenizer(args.model, args.revision, template)
    if not args.skip_template_check:
        generate.render_probe(tokenizer)
    jobs = _jobs(tasks, args.seed, args.served_model_name)
    longest = max(generate.count_prompt_tokens(tokenizer, job["messages"], effort) for job in jobs)
    adapter = generate.resolve_adapter(args.adapter) if args.adapter else ""
    if adapter:
        for job in list(jobs):
            trained = dict(job)
            trained["key"] = "trained\n" + job["key"]
            trained["model"] = args.lora_name
            jobs.append(trained)
    command = generate.build_serve_command(
        model=args.model,
        revision=args.revision,
        template=str(template),
        served_model_name=args.served_model_name,
        port=args.port,
        max_model_len=generate.context_length(longest, args.max_tokens),
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        adapter=adapter,
        lora_name=args.lora_name,
    )
    started = time.monotonic()
    with generate.VllmServer(
        command, port=args.port, log_path=args.out / "vllm.log", boot_timeout=args.boot_timeout
    ) as server:
        results, errors = generate.complete_jobs(
            server.base_url,
            jobs,
            workers=args.workers,
            deadline=time.monotonic() + args.max_seconds,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            reasoning_effort=effort,
            timeout=args.request_timeout,
        )
    if errors or len(results) != len(jobs):
        raise RuntimeError(
            f"general check incomplete ({len(results)}/{len(jobs)}). errors:\n" + "\n".join(errors[:12])
        )
    payload = _score_tasks(tasks, results, bool(adapter))
    payload.update(
        {
            "imports": imports,
            "model": args.model,
            "adapter": adapter,
            "seed": args.seed,
            "reasoning_effort": effort,
            "seconds": round(time.monotonic() - started, 3),
            "design": (
                "Fixed prefixes of cais/mmlu test (config all) and openai/gsm8k test (config main), "
                "plus 150 in-tree instruction checks. Accuracy uses the final content only. "
                "The difference CI is a paired item bootstrap, seed 0, 2000 resamples."
            ),
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    summary = {key: value for key, value in payload.items() if key != "items"}
    sys.stdout.write(json.dumps(summary) + "\n")
    return payload


def _load_tasks(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    cache = args.cache or (args.out / "cache")
    cache.mkdir(parents=True, exist_ok=True)
    mmlu = _cached(cache / "mmlu.json", lambda: _eval()._load_hub("cais/mmlu:all", "test"))[: args.mmlu]
    gsm = _cached(cache / "gsm8k.json", lambda: _eval()._load_hub("openai/gsm8k:main", "test"))[: args.gsm8k]
    instructions = instruction_items()[: args.instructions]
    if not mmlu or not gsm or not instructions:
        raise ValueError("a general-check subset came back empty")
    return {"mmlu": mmlu, "gsm8k": gsm, "instructions": instructions}


def _cached(path: Path, loader: Any) -> list[dict[str, Any]]:
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"{path} is not a JSON list")
        return loaded
    rows = loader()
    path.write_text(json.dumps(rows) + "\n", encoding="utf-8")
    return rows


def _jobs(tasks: dict[str, list[dict[str, Any]]], seed: int, model: str) -> list[dict[str, Any]]:
    jobs = []
    for index, row in enumerate(tasks["mmlu"]):
        item_id = str(row.get("id", f"mmlu-{index}"))
        jobs.append(
            {
                "key": f"mmlu\n{item_id}",
                "messages": mmlu_messages(row),
                "model": model,
                "seed": seed,
                "task": "mmlu",
                "id": item_id,
            }
        )
    for index, row in enumerate(tasks["gsm8k"]):
        item_id = str(row.get("id", f"gsm-{index}"))
        jobs.append(
            {
                "key": f"gsm8k\n{item_id}",
                "messages": gsm_messages(row),
                "model": model,
                "seed": seed,
                "task": "gsm8k",
                "id": item_id,
            }
        )
    for item in tasks["instructions"]:
        jobs.append(
            {
                "key": f"instructions\n{item['id']}",
                "messages": instruction_messages(item),
                "model": model,
                "seed": seed,
                "task": "instructions",
                "id": item["id"],
            }
        )
    return jobs


def _score_tasks(
    tasks: dict[str, list[dict[str, Any]]], results: dict[str, dict[str, Any]], have_trained: bool
) -> dict[str, Any]:
    items = []
    by_task: dict[str, list[bool]] = {"mmlu": [], "gsm8k": [], "instructions": []}
    trained_by_task: dict[str, list[bool]] = {"mmlu": [], "gsm8k": [], "instructions": []}
    instructions = {item["id"]: item for item in tasks["instructions"]}
    for index, row in enumerate(tasks["mmlu"]):
        item_id = str(row.get("id", f"mmlu-{index}"))
        base_ok, trained_ok, record = _pair(
            results, "mmlu", item_id, have_trained, lambda content, row=row: mmlu_correct(content, row["answer"])
        )
        by_task["mmlu"].append(base_ok)
        if trained_ok is not None:
            trained_by_task["mmlu"].append(trained_ok)
        items.append(record)
    for index, row in enumerate(tasks["gsm8k"]):
        item_id = str(row.get("id", f"gsm-{index}"))
        base_ok, trained_ok, record = _pair(
            results,
            "gsm8k",
            item_id,
            have_trained,
            lambda content, row=row: gsm_correct(content, str(row["answer"])),
        )
        by_task["gsm8k"].append(base_ok)
        if trained_ok is not None:
            trained_by_task["gsm8k"].append(trained_ok)
        items.append(record)
    for item in tasks["instructions"]:
        spec = instructions[item["id"]]
        base_ok, trained_ok, record = _pair(
            results,
            "instructions",
            item["id"],
            have_trained,
            lambda content, spec=spec: check_instruction(spec["kind"], spec["argument"], content),
        )
        by_task["instructions"].append(base_ok)
        if trained_ok is not None:
            trained_by_task["instructions"].append(trained_ok)
        items.append(record)
    reports = {}
    pooled_base: list[bool] = []
    pooled_trained: list[bool] = []
    for name in ("mmlu", "gsm8k", "instructions"):
        trained = trained_by_task[name] if have_trained else None
        reports[name] = _task_report(by_task[name], trained)
        pooled_base.extend(by_task[name])
        if trained is not None:
            pooled_trained.extend(trained)
    overall = _task_report(pooled_base, pooled_trained if have_trained else None)
    return {"tasks": reports, "overall": overall, "items": items}


def _pair(
    results: dict[str, dict[str, Any]], task: str, item_id: str, have_trained: bool, judge: Any
) -> tuple[bool, bool | None, dict[str, Any]]:
    base = results[f"{task}\n{item_id}"]
    base_ok = bool(judge(base["content"]))
    trained_ok = None
    record: dict[str, Any] = {
        "task": task,
        "id": item_id,
        "base_correct": base_ok,
        "content": base["content"],
        "reasoning_content": base["reasoning_content"],
    }
    if have_trained:
        trained = results[f"trained\n{task}\n{item_id}"]
        trained_ok = bool(judge(trained["content"]))
        record["trained_correct"] = trained_ok
        record["trained_content"] = trained["content"]
    return base_ok, trained_ok, record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI for the capability check or the import probe."""
    generate = _generate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--model", default=generate.MODEL_ID)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--mmlu", type=int, default=300)
    parser.add_argument("--gsm8k", type=int, default=300)
    parser.add_argument("--instructions", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=generate.DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=generate.DEFAULT_TOP_P)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--revision", default=generate.MODEL_REVISION)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--served-model-name", default=generate.MODEL_ID)
    parser.add_argument("--lora-name", default=generate.LORA_NAME)
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--skip-template-check", action="store_true")
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--boot-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args(argv)
    if not args.probe_only and args.out is None:
        parser.error("--out is required unless --probe-only")
    if args.out is not None and not args.probe_only:
        _eval().reject_repo_output(args.out)
    return args


def main(argv: list[str] | None = None) -> None:
    """Probe the image or score the fixed general-capability subsets."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_check(parse_args(argv))


if __name__ == "__main__":
    main()
