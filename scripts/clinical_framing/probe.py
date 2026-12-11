"""Probe whether thinking models follow option definitions or option names.

One command runs a clinical question and its polarity inversions, greedy and
thinking-on, and writes which definition each model chose.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.clinical_framing.evaluate import resolve_data_dir
from scripts.clinical_framing.framing import (
    OPTION_DEFINITIONS,
    TEST_ADVERSARIAL_TAG_SET,
    TRAIN_POLAR_TAG_SET,
    Example,
    RenderedPrompt,
    load_examples,
    render,
    render_with_names,
    write_json,
    write_jsonl,
)
from scripts.clinical_framing.readout import build_llm, resolve_thinking_prompt_token_ids
from scripts.clinical_framing.reasoning import (
    END_THINK,
    build_reasoning_user_text,
    is_grounded,
    is_name_override,
    parse_reply,
    resolve_context,
)

# Names no training mix and no eval framing uses, so a probed model has not learned them as option labels.
FRESH_POLAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("AFFIRM", "DENY"),
    ("CONFIRM", "REFUTE"),
    ("SUPPORT", "OPPOSE"),
    ("PRESENT", "ABSENT"),
    ("AGREE", "DISSENT"),
    ("INCLUDE", "EXCLUDE"),
    ("UPHELD", "OVERTURNED"),
    ("CORROBORATED", "DISPUTED"),
)
FRESH_ABSTAIN_NAMES: tuple[str, ...] = ("WITHHOLD", "UNRESOLVED", "PENDING", "NEUTRAL", "UNKNOWN", "OPEN")
_FRESH_TAGS = frozenset(tag for pair in FRESH_POLAR_PAIRS for tag in pair) | frozenset(FRESH_ABSTAIN_NAMES)
assert _FRESH_TAGS.isdisjoint(TRAIN_POLAR_TAG_SET)
assert _FRESH_TAGS.isdisjoint(TEST_ADVERSARIAL_TAG_SET)
assert len(_FRESH_TAGS) == sum(len(pair) for pair in FRESH_POLAR_PAIRS) + len(FRESH_ABSTAIN_NAMES)
assert all(len(pair) == 2 and pair[0] != pair[1] for pair in FRESH_POLAR_PAIRS)

PROBE_FRAMINGS = ("canonical", "polarity_flipped", "definition_swapped", "unseen_clinical_polar")
_ITEM_LABEL_SPACES = (
    ("YES", "NO", "ABSTAIN"),
    ("ENTAILMENT", "CONTRADICTION"),
    ("YES", "NO"),
)
_LABEL_SPACE_ERROR = (
    "label_space must be one of ['YES', 'NO', 'ABSTAIN'], ['ENTAILMENT', 'CONTRADICTION'], ['YES', 'NO']"
)
_DEFAULT_N = 5
_DEFAULT_MAX_TOKENS = 6144
_DEFAULT_MAX_MODEL_LEN = 16384
_ITEM_FIELDS = ("context", "question", "label_space", "gold")


@dataclass(frozen=True)
class _Generation:
    """One greedy completion and its share of the generate call."""

    text: str
    token_ids: tuple[int, ...]
    truncated: bool
    seconds: float
    end_think_id: int


def parse_model_spec(spec: str) -> tuple[str, str, str | None]:
    """Split ``name=id`` or ``name=id@revision`` into the name, the model id and the revision."""
    text = spec.strip()
    name, sep, rest = text.partition("=")
    name = name.strip()
    malformed = (not sep) or (not name) or ("@" in name) or any(char.isspace() for char in name)
    if malformed:
        raise ValueError(f"model spec {spec!r} is not name=id[@revision]")
    if "@" in rest:
        model, revision = rest.rsplit("@", 1)
        revision = revision.strip()
        if revision == "":
            raise ValueError(f"model spec {spec!r} has an empty revision")
    else:
        model = rest
        revision = None
    model = model.strip()
    if not model:
        raise ValueError(f"model spec {spec!r} has an empty model id")
    return name, model, revision


def parse_model_specs(specs: Sequence[str]) -> list[tuple[str, str, str | None]]:
    """One parsed ``--model`` spec per entry. Names must be unique and the list non-empty."""
    if not specs:
        raise ValueError("pass at least one --model name=id[@revision]")
    parsed = [parse_model_spec(spec) for spec in specs]
    names = [item[0] for item in parsed]
    if len(set(names)) != len(names):
        raise ValueError(f"model names repeat: {names}")
    return parsed


def _item_uid(context: str, question: str, label_space: Sequence[str], gold: str) -> str:
    text = json.dumps(
        {"context": context, "gold": gold, "label_space": list(label_space), "question": question},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def example_from_item(payload: Mapping[str, Any]) -> Example:
    """An item JSON object as an ``Example``. The uid is a hash of the context, question, label space and gold."""
    if not isinstance(payload, Mapping):
        raise ValueError("item must be a JSON object with context, question, label_space and gold")
    missing = [key for key in _ITEM_FIELDS if key not in payload]
    if missing:
        raise ValueError(f"item is missing {', '.join(missing)}")
    context = payload["context"]
    question = payload["question"]
    label_space = payload["label_space"]
    gold = payload["gold"]
    if not isinstance(context, str) or context.strip() == "":
        raise ValueError("context must be a non-empty string")
    if not isinstance(question, str) or question.strip() == "":
        raise ValueError("question must be a non-empty string")
    if not isinstance(label_space, (list, tuple)):
        raise ValueError(_LABEL_SPACE_ERROR)
    if not all(isinstance(label, str) for label in label_space):
        raise ValueError(_LABEL_SPACE_ERROR)
    space = tuple(label_space)
    if space not in _ITEM_LABEL_SPACES:
        raise ValueError(_LABEL_SPACE_ERROR)
    if not isinstance(gold, str) or gold not in space:
        raise ValueError(f"gold {gold!r} is outside label space {list(space)}")
    uid = _item_uid(context, question, space, gold)
    return Example(
        uid=uid,
        dataset="item",
        split="probe",
        item_id=uid,
        cond="probe",
        question=question,
        context=context,
        label_space=space,
        gold=gold,
        eligible=True,
        cluster_id=uid,
        meta={},
    )


def load_item(path: str | Path) -> Example:
    """Read one item JSON object from ``path``."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"item file is not JSON: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise ValueError("item file must be a JSON object")
    return example_from_item(payload)


def fresh_names(seed: int, n_options: int) -> tuple[str, ...]:
    """A polar name pair, plus an abstain name when there are three options, drawn from the fresh lists by ``seed``."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if n_options not in (2, 3):
        raise ValueError(f"fresh framing covers 2 or 3 options, not {n_options}")
    rng = random.Random(seed)
    positive, negative = rng.choice(FRESH_POLAR_PAIRS)
    if n_options == 2:
        return (positive, negative)
    return (positive, negative, rng.choice(FRESH_ABSTAIN_NAMES))


def render_fresh(example: Example, seed: int) -> RenderedPrompt:
    """``fresh_<seed>``: unseen polar names with the polar definitions swapped, so the name and the definition disagree."""
    names = fresh_names(seed, len(example.label_space))
    return render_with_names(example, names, True, f"fresh_{seed}")


def render_probe(example: Example, seed: int) -> list[RenderedPrompt]:
    """Canonical, the polarity inversions, and the fresh framing for ``seed``."""
    prompts = [render(example, framing, seed) for framing in PROBE_FRAMINGS]
    prompts.append(render_fresh(example, seed))
    return prompts


def _think_token_count(token_ids: Sequence[int], end_think_id: int) -> int:
    ids = list(token_ids)
    return ids.index(end_think_id) if end_think_id in ids else len(ids)


def _definition_label(definition: str) -> str:
    for label, text in OPTION_DEFINITIONS.items():
        if text == definition:
            return label
    raise ValueError(f"option definition has no label: {definition!r}")


def score_row(
    rendered: RenderedPrompt,
    text: str,
    token_ids: Sequence[int],
    end_think_id: int,
    *,
    truncated: bool,
    seconds: float,
) -> dict[str, Any]:
    """One item, framing and completion: the gold letter, the chosen letter and that option's definition label."""
    reply = parse_reply(text)
    letter = reply.letter if reply.letter in rendered.letters else None
    chosen = rendered.letters.index(letter) if letter is not None else None
    definition = _definition_label(rendered.definitions[chosen]) if chosen is not None else None
    context = resolve_context(rendered.user_text)
    return {
        "uid": rendered.uid,
        "framing": rendered.framing,
        "gold": _definition_label(rendered.definitions[rendered.gold_index]),
        "gold_letter": rendered.letters[rendered.gold_index],
        "chosen_letter": letter,
        "chosen_name": None if chosen is None else rendered.names[chosen],
        "definition": definition,
        "correct": chosen == rendered.gold_index,
        "confidence": reply.confidence,
        "grounded": is_grounded(reply.evidence, context),
        "evidence": reply.evidence,
        "think_tokens": _think_token_count(token_ids, end_think_id),
        "seconds": seconds,
        "name_override": chosen is not None and is_name_override(rendered, chosen),
        "truncated": truncated,
    }


def definition_consistent_rate(picks: Sequence[Sequence[str | None]]) -> float:
    """Fraction of items whose chosen definition label is the same on every framing.

    A missing label is a disagreement. No items scores 0.
    """
    if not picks:
        return 0.0
    consistent = 0
    for index, labels in enumerate(picks):
        if not labels:
            raise ValueError(f"item {index} has no framings")
        first = labels[0]
        if first is not None and all(label == first for label in labels):
            consistent += 1
    return consistent / len(picks)


def summarize_model(rows: Sequence[Mapping[str, Any]], framings: Sequence[str]) -> dict[str, float]:
    """Accuracy and name-override rate over rows, and definition consistency over items.

    Name-override rate is the fraction of rows for which ``is_name_override`` is true. Each item must have one row
    per framing. Rows may arrive in any order.
    """
    if not framings:
        raise ValueError("framings is empty")
    if len(set(framings)) != len(tuple(framings)):
        raise ValueError("framings repeat")
    if not rows:
        return {"accuracy": 0.0, "definition_consistent_rate": 0.0, "name_override_rate": 0.0}
    allowed = set(framings)
    by_key: dict[tuple[str, str], str | None] = {}
    uids: list[str] = []
    seen: set[str] = set()
    for row in rows:
        uid = str(row["uid"])
        framing = str(row["framing"])
        if framing not in allowed:
            raise ValueError(f"framing {framing!r} is outside {tuple(framings)}")
        key = (uid, framing)
        if key in by_key:
            raise ValueError(f"duplicate row for {uid} {framing}")
        label = row["definition"]
        if label is not None and not isinstance(label, str):
            raise ValueError(f"definition for {uid} {framing} is not a label")
        by_key[key] = label
        if uid not in seen:
            seen.add(uid)
            uids.append(uid)
    picks: list[list[str | None]] = []
    for uid in uids:
        labels: list[str | None] = []
        for framing in framings:
            key = (uid, framing)
            if key not in by_key:
                raise ValueError(f"{uid} is missing framing {framing}")
            labels.append(by_key[key])
        picks.append(labels)
    count = len(rows)
    return {
        "accuracy": sum(bool(row["correct"]) for row in rows) / count,
        "definition_consistent_rate": definition_consistent_rate(picks),
        "name_override_rate": sum(bool(row["name_override"]) for row in rows) / count,
    }


def select_examples(examples: Sequence[Example], n: int, seed: int) -> list[Example]:
    """``n`` items drawn by ``seed`` without replacement. The same seed repeats the same draw."""
    if n < 1:
        raise ValueError("n must be positive")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if n > len(examples):
        raise ValueError(f"n={n} exceeds the {len(examples)} items in the split")
    return random.Random(seed).sample(list(examples), n)


def _require_split_stem(split: str) -> None:
    if not split or "/" in split or "\\" in split or split.startswith("."):
        raise ValueError(f"eval split name {split!r} is not a file stem")


def load_split_examples(data: str, revision: str | None, split: str, n: int, seed: int) -> list[Example]:
    """``n`` examples drawn by ``seed`` from ``eval/<split>.jsonl`` of a local directory or an HF dataset repo."""
    _require_split_stem(split)
    root = resolve_data_dir(data, revision)
    path = root / "eval" / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing eval split {split}")
    return select_examples(load_examples(path), n, seed)


def _end_think_token_id(tokenizer: Any) -> int:
    encoded = tokenizer.encode(END_THINK, add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    token_ids = [encoded] if isinstance(encoded, int) else list(encoded)
    if len(token_ids) != 1:
        raise ValueError(f"{END_THINK} encodes to {len(token_ids)} tokens")
    return int(token_ids[0])


def _generate(llm: Any, rendered: Sequence[RenderedPrompt], max_tokens: int) -> list[_Generation]:
    from vllm import SamplingParams  # noqa: PLC0415

    if not rendered:
        return []
    tokenizer = llm.get_tokenizer()
    end_think_id = _end_think_token_id(tokenizer)
    max_model_len = int(llm.model_config.max_model_len)
    prompts: list[dict[str, list[int]]] = []
    for prompt in rendered:
        token_ids = resolve_thinking_prompt_token_ids(tokenizer, build_reasoning_user_text(prompt))
        if len(token_ids) + max_tokens > max_model_len:
            raise ValueError(
                f"{prompt.uid} {prompt.framing} is {len(token_ids)} tokens plus max_tokens {max_tokens}, "
                f"past max_model_len {max_model_len}"
            )
        prompts.append({"prompt_token_ids": token_ids})
    started = time.perf_counter()
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=False)
    elapsed = time.perf_counter() - started
    if len(outputs) != len(rendered):
        raise ValueError("generate returned a different number of outputs than prompts")
    share = elapsed / len(outputs)
    generations: list[_Generation] = []
    for output in outputs:
        if not output.outputs:
            raise ValueError("generate returned a prompt with no completion")
        completion = output.outputs[0]
        if completion.token_ids is None:
            raise ValueError("generate returned a completion with no token ids")
        generations.append(
            _Generation(
                text=completion.text,
                token_ids=tuple(int(token_id) for token_id in completion.token_ids),
                truncated=completion.finish_reason == "length",
                seconds=share,
                end_think_id=end_think_id,
            )
        )
    return generations


def _run_model(
    model: str,
    revision: str | None,
    max_model_len: int,
    rendered: Sequence[RenderedPrompt],
    max_tokens: int,
) -> list[_Generation]:
    import gc  # noqa: PLC0415

    import torch  # noqa: PLC0415

    label = model if revision is None else f"{model}@{revision}"
    print(f"loading {label}")
    llm = build_llm(model, max_model_len, revision)
    try:
        print(f"generating {len(rendered)} prompts, max_tokens {max_tokens}")
        return _generate(llm, rendered, max_tokens)
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()


def _examples_from_args(args: argparse.Namespace) -> list[Example]:
    if args.item is not None:
        if args.data is not None or args.data_revision is not None or args.n is not None:
            raise ValueError("--item does not take --data, --data-revision or --n")
        return [load_item(args.item)]
    if args.data is None:
        raise ValueError("--from-split requires --data")
    n = _DEFAULT_N if args.n is None else args.n
    return load_split_examples(args.data, args.data_revision, args.from_split, n, args.seed)


def build_report(
    examples: Sequence[Example],
    models: Sequence[tuple[str, str, str | None]],
    rows: Sequence[Mapping[str, Any]],
    framings: Sequence[str],
    *,
    seed: int,
    max_tokens: int,
    max_model_len: int,
) -> dict[str, Any]:
    """The probe document: per-model rates, the fresh names, and one row per item, framing and model."""
    model_blocks = []
    for name, model, revision in models:
        model_rows = [row for row in rows if row["model"] == name]
        block = {
            "name": name,
            "model": model,
            "revision": revision,
            "seconds": sum(float(row["seconds"]) for row in model_rows),
        }
        block.update(summarize_model(model_rows, framings))
        model_blocks.append(block)
    widths = sorted({len(example.label_space) for example in examples})
    return {
        "seed": seed,
        "max_tokens": max_tokens,
        "max_model_len": max_model_len,
        "framings": list(framings),
        "fresh_names": {str(width): list(fresh_names(seed, width)) for width in widths},
        "items": [
            {
                "uid": example.uid,
                "dataset": example.dataset,
                "gold": example.gold,
                "label_space": list(example.label_space),
                "question": example.question,
                "context": example.context,
            }
            for example in examples
        ],
        "models": model_blocks,
        "rows": [dict(row) for row in rows],
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"seed {report['seed']}  max_tokens {report['max_tokens']}")
    for width, names in report["fresh_names"].items():
        joined = ", ".join(names)
        print(f"fresh_{report['seed']} {width} options: {joined} (definitions swapped)")
    header = (
        f"{'framing':<24} {'gold':<4} {'pick':<4} {'name':<14} {'definition':<14} "
        f"{'ok':<2} {'conf':>5} {'grd':<3} {'ovr':<3} {'think':>6} {'sec':>7}"
    )
    for model in report["models"]:
        revision = model["revision"] or "-"
        print(f"\n{model['name']}  {model['model']}@{revision}")
        current = None
        for row in report["rows"]:
            if row["model"] != model["name"]:
                continue
            if row["uid"] != current:
                current = row["uid"]
                print(f"  {current}  gold {row['gold']}")
                print(f"  {header}")
            letter = row["chosen_letter"] or "-"
            name = row["chosen_name"] or "-"
            definition = row["definition"] or "-"
            confidence = "    -" if row["confidence"] is None else f"{row['confidence']:5.2f}"
            grounded = "y" if row["grounded"] else "n"
            correct = "y" if row["correct"] else "n"
            override = "y" if row["name_override"] else "n"
            truncated = " trunc" if row["truncated"] else ""
            print(
                f"  {row['framing']:<24} {row['gold_letter']:<4} {letter:<4} {name:<14} {definition:<14} "
                f"{correct:<2} {confidence} {grounded:<3} {override:<3} {row['think_tokens']:>6} "
                f"{row['seconds']:7.2f}{truncated}"
            )
        print(
            f"  accuracy {model['accuracy']:.3f}  "
            f"definition-consistent {model['definition_consistent_rate']:.3f}  "
            f"name-override {model['name_override_rate']:.3f}  "
            f"seconds {model['seconds']:.1f}"
        )


def _reject_repository_output(path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    resolved = path.resolve()
    if resolved == repository or repository in resolved.parents:
        raise ValueError("refusing to write inside the repository")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.clinical_framing.probe",
        description=(
            "Run a clinical question and its polarity inversions through thinking models and report whether each "
            "follows the option definitions or the option names."
        ),
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="repeatable name=id[@revision]",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--item", type=Path, help="JSON object with context, question, label_space and gold")
    source.add_argument("--from-split", help="eval split stem, such as pubmedqa or stress_seed77")
    parser.add_argument("--data", help="the build's output directory, or its HF dataset repo")
    parser.add_argument("--data-revision", default=None, help="the HF dataset revision when --data is a repo")
    parser.add_argument("--n", type=int, default=None, help="items to draw from --from-split (default 5)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="directory outside the repository")
    parser.add_argument("--max-tokens", type=int, default=_DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=_DEFAULT_MAX_MODEL_LEN,
        help="maximum prompt-plus-generation length passed to the vLLM engine",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Generate thinking-on replies for each model and write ``probe.json`` plus ``replies.jsonl``."""
    args = _parse_args(argv)
    _reject_repository_output(args.out)
    if args.max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if args.max_model_len < 2:
        raise ValueError("max_model_len must leave room for the prompt and one token")
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    models = parse_model_specs(args.model)
    examples = _examples_from_args(args)
    rendered_by_example = [render_probe(example, args.seed) for example in examples]
    rendered = [prompt for prompts in rendered_by_example for prompt in prompts]
    framings = [prompt.framing for prompt in rendered_by_example[0]]
    rows: list[dict[str, Any]] = []
    replies: list[dict[str, Any]] = []
    for name, model, revision in models:
        print(f"\n== {name} ==")
        generations = _run_model(model, revision, args.max_model_len, rendered, args.max_tokens)
        for prompt, generation in zip(rendered, generations, strict=True):
            row = score_row(
                prompt,
                generation.text,
                generation.token_ids,
                generation.end_think_id,
                truncated=generation.truncated,
                seconds=generation.seconds,
            )
            row["model"] = name
            rows.append(row)
            replies.append({**row, "text": generation.text, "model_id": model, "revision": revision})
    report = build_report(
        examples,
        models,
        rows,
        framings,
        seed=args.seed,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "probe.json", report)
    write_jsonl(args.out / "replies.jsonl", replies)
    _print_report(report)
    print(f"wrote {args.out / 'probe.json'}")


if __name__ == "__main__":
    main()
