"""Verbatim-grounded thinking-on SFT rows: an item pool disjoint from every eval set, drafted traces whose quote is
checked as an exact substring of the rendered context, and the rows that bind one clinical truth to each framing.

A row's think block separates the four steps (``Quote``, ``Clinical_Truth``, ``Option_Binding``, ``Confidence``),
and the reply ends with the ``Evidence`` / ``Confidence`` / ``Answer`` lines the reasoning evaluation parses.
Revise pairs are one PubMedQA item with and without its results (``C`` vs ``C_ablated``); preserve pairs are one
trace rendered under two framings.

  python -m scripts.clinical_framing.verified_sft pool --items I --raw R --tokenizer T --eval-data D --out O
  python -m scripts.clinical_framing.verified_sft draft --out O     # OPENAI_API_KEY; resumable
  python -m scripts.clinical_framing.verified_sft assemble --out O
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scripts.clinical_framing.contamination import drop_contaminated
from scripts.clinical_framing.framing import (
    OPTION_DEFINITIONS,
    TEST_ADVERSARIAL_TAG_SET,
    TRAIN_ABSTAIN_TAGS,
    TRAIN_POLAR_PAIRS,
    Example,
    RenderedPrompt,
    load_examples,
    render,
    render_with_names,
    resolve_train_framing,
    save_examples,
    write_json,
    write_jsonl,
)
from scripts.clinical_framing.reasoning import (
    END_THINK,
    MIN_QUOTE_CHARS,
    build_reasoning_user_text,
    is_grounded,
)
from scripts.clinical_framing.splits import clip_training_contexts, load_all_splits
from scripts.clinical_framing.tokenizer_audit import load_tokenizer

INSUFFICIENT_QUOTE = "INSUFFICIENT_EVIDENCE"
TRUTHS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT")
GOLD_TRUTH = {
    "YES": "SUPPORTED",
    "ENTAILMENT": "SUPPORTED",
    "NO": "CONTRADICTED",
    "CONTRADICTION": "CONTRADICTED",
    "ABSTAIN": "INSUFFICIENT",
}
# Items per source, before drafting losses: PubMedQA items count twice (C and C_ablated).
POOL_SIZES = {"pqa_artificial": 900, "nli4ct_p": 750, "medhallu_hard": 750}
# Training quotes are widened to at least this many characters: rows quoting table cells just above
# MIN_QUOTE_CHARS taught replies to quote cells just below it.
TRAIN_QUOTE_MIN_CHARS = 40
# Training-only option names that read like a clinical truth, so a name can equal the truth word while its
# definition says the opposite. None is an evaluation tag.
COLLIDING_POLAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("SUPPORTED", "REFUTED"),
    ("CONFIRMED", "DENIED"),
    ("AGREES", "CONFLICTS"),
)
# Share of traces that also render under a second framing (a preserve pair).
PRESERVE_SHARE = 0.4
assert TEST_ADVERSARIAL_TAG_SET.isdisjoint(name for pair in COLLIDING_POLAR_PAIRS for name in pair)
PRESERVE_SEED = 2
BLIND_SAMPLES = 5
CONFIDENCE_FLOOR = 0.3
CONFIDENCE_CEIL = 0.95
MAX_REASONING_WORDS = 110
TRACE_MODEL = "gpt-5.4-mini"
BLIND_MODEL = "gpt-4.1-mini"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
EVAL_FILES = (
    "pubmedqa",
    "medhallu_hard",
    "healthcontradict",
    "nli4ct_p",
    "stress_seed77",
    "stress_seed78",
    "stress_seed79",
    "val",
    "mmlu",
)

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def _rank(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def truth_of(example: Example) -> str:
    """The clinical truth of ``example``'s gold label, independent of how options are named or ordered."""
    return GOLD_TRUTH[example.gold]


def _truth_meaning(example: Example, truth: str) -> str:
    if example.dataset == "nli4ct_p":
        return {
            "SUPPORTED": "the clinical trial premise entails the statement",
            "CONTRADICTED": "the clinical trial premise contradicts the statement",
        }[truth]
    return {
        "SUPPORTED": "the evidence supports answering yes to the question",
        "CONTRADICTED": "the evidence supports answering no to the question",
        "INSUFFICIENT": "the evidence is insufficient or missing to answer yes or no",
    }[truth]


def _truth_space(example: Example) -> tuple[str, ...]:
    return tuple(GOLD_TRUTH[label] for label in example.label_space)


def _medhallu_train(items_dir: Path, test_uids: set[str], blocked_pubids: set[int]) -> list[Example]:
    """MedHallu hard items outside the evaluated sample, off PubMedQA-labeled abstracts and every blocked PMID."""
    rows = [json.loads(line) for line in (items_dir / "medhallu_hard.jsonl").open(encoding="utf-8")]
    kept: list[Example] = []
    for row in rows:
        pubid = int(row["meta"]["pubid"])
        uid = f"medhallu_hard:{row['item_id']}:C"
        gold = row["gold"]["C"]
        if row["meta"].get("in_pqa_labeled") is not False or uid in test_uids or pubid in blocked_pubids:
            continue
        if gold not in ("YES", "NO"):
            continue
        kept.append(
            Example(
                uid=uid,
                dataset="medhallu_hard",
                split="train",
                item_id=str(row["item_id"]),
                cond="C",
                question=row["question"],
                context=row["contexts"]["C"],
                label_space=("YES", "NO"),
                gold=gold,
                eligible=True,
                cluster_id=f"pubid:{pubid}",
                meta={"pubid": pubid, "difficulty": row["meta"].get("difficulty")},
            )
        )
    return kept


def _balanced(examples: Sequence[Example], n: int) -> list[Example]:
    """Up to ``n`` examples, hash-ordered, alternating over gold labels so a minority label is not crowded out."""
    by_gold: dict[str, list[Example]] = {}
    for example in sorted(examples, key=lambda e: _rank(f"v3|{e.uid}")):
        by_gold.setdefault(example.gold, []).append(example)
    chosen: list[Example] = []
    while len(chosen) < n and any(by_gold.values()):
        for label in sorted(by_gold):
            if by_gold[label] and len(chosen) < n:
                chosen.append(by_gold[label].pop(0))
    return chosen


def select_pool(train: Sequence[Example], sizes: dict[str, int]) -> list[Example]:
    """The drafted pool: PubMedQA items with both conditions (revise pairs), NLI4CT and MedHallu by label."""
    pool: list[Example] = []
    pqa_items = sorted({e.item_id for e in train if e.dataset == "pqa_artificial"}, key=lambda i: _rank(f"v3|{i}"))
    keep_items = set(pqa_items[: sizes["pqa_artificial"]])
    by_item: dict[str, list[Example]] = {}
    for example in train:
        if example.dataset == "pqa_artificial" and example.item_id in keep_items:
            by_item.setdefault(example.item_id, []).append(example)
    for item in sorted(by_item):
        if {e.cond for e in by_item[item]} == {"C", "C_ablated"}:
            pool.extend(sorted(by_item[item], key=lambda e: e.cond))
    for dataset in ("nli4ct_p", "medhallu_hard"):
        pool.extend(_balanced([e for e in train if e.dataset == dataset], sizes[dataset]))
    return pool


def build_pool(items_dir: Path, raw_dir: Path, tokenizer_dir: Path, eval_data: Path, out: Path) -> dict[str, Any]:
    """Write ``pool.jsonl`` and ``pool_audit.json``: train items whose PMIDs and NCT ids no eval item shares, clipped
    to the training prompt budget, with exact and near duplicates of any eval item dropped."""
    tokenizer = load_tokenizer(tokenizer_dir)
    splits, leakage = load_all_splits(items_dir, raw_dir, tokenizer=tokenizer)
    eval_pool = [example for name in EVAL_FILES for example in load_examples(eval_data / "eval" / f"{name}.jsonl")]
    test_uids = {example.uid for example in splits["test"]}
    blocked = {
        int(example.meta["pubid"])
        for example in [*splits["test"], *splits["val"], *eval_pool]
        if example.meta.get("pubid") is not None
    }
    medhallu = _medhallu_train(items_dir, test_uids, blocked)
    train_pubids = {int(e.meta["pubid"]) for e in splits["train"] if e.meta.get("pubid") is not None}
    medhallu = [e for e in medhallu if int(e.meta["pubid"]) not in train_pubids]
    candidates, _, _ = clip_training_contexts([*splits["train"], *medhallu], tokenizer)
    clean, near = drop_contaminated(candidates, eval_pool)
    pool = select_pool(clean, POOL_SIZES)
    pool_pubids = {int(e.meta["pubid"]) for e in pool if e.meta.get("pubid") is not None}
    overlap = len(pool_pubids & blocked)
    if overlap:
        raise AssertionError(f"{overlap} pool PMIDs appear in an eval or val set")
    eval_uids = {example.uid for example in eval_pool}
    if any(example.uid in eval_uids for example in pool):
        raise AssertionError("a pool uid is an eval uid")
    save_examples(out / "pool.jsonl", pool)
    audit = {
        "split_leakage": leakage,
        "near_duplicates_dropped": {k: v for k, v in near.items() if not isinstance(v, list)},
        "eval_pmid_overlap": overlap,
        "eval_uid_overlap": 0,
        "medhallu_train_candidates": len(medhallu),
        "pool": dict(Counter(f"{e.dataset}:{e.gold}" for e in pool)),
        "excluded_sources": {
            "healthcontradict": "every question cluster is in the eval split; no clean train items exist",
        },
    }
    write_json(out / "pool_audit.json", audit)
    return audit


def _chat(api_key: str, payload: dict[str, Any], attempts: int = 6) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(attempts):
        request = urllib.request.Request(
            OPENAI_URL, data=body, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.loads(response.read())
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as error:
            status = getattr(error, "code", None)
            if status is not None and status < 500 and status != 429:
                raise
            time.sleep(min(60, 2**attempt + random.random()))
    raise RuntimeError(f"OpenAI request failed {attempts} times")


def _item_block(example: Example) -> str:
    label = "Statement" if example.dataset == "nli4ct_p" else "Question"
    return f"Context:\n{example.context.strip()}\n\n{label}:\n{example.question.strip()}"


def _blind_prompt(example: Example) -> str:
    space = _truth_space(example)
    lines = "\n".join(f"- {truth}: {_truth_meaning(example, truth)}" for truth in space)
    return f"{_item_block(example)}\n\nWhich verdict holds?\n{lines}\n\nReply with only the verdict word."


def _trace_prompt(example: Example, feedback: str | None) -> str:
    truth = truth_of(example)
    meaning = _truth_meaning(example, truth)
    if truth == "INSUFFICIENT":
        ask = (
            '{"quote": null, "reasoning": "<2-3 sentences, at most 80 words: what the context reports and what a '
            'verdict would need that it lacks>", "truth": "INSUFFICIENT"}'
        )
    else:
        ask = (
            '{"quote": "<one sentence or clause of at least 8 words copied character for character from the '
            'context, the one that most directly decides the verdict; no ellipses, no edits>", "reasoning": "<2-4 '
            f"sentences, at most {MAX_REASONING_WORDS - 20} words, on why that text makes the verdict hold; no option "
            f'letters or labels>", "truth": "{truth}"}}'
        )
    prompt = (
        f"{_item_block(example)}\n\nThe verified verdict is {truth}: {meaning}. Write the evidence note a careful "
        f"clinical reviewer would write for it, as JSON only:\n{ask}"
    )
    return prompt if feedback is None else f"{prompt}\n\nYour previous answer was rejected: {feedback}"


def _parse_json(text: str) -> dict[str, Any] | None:
    match = _JSON_BLOCK.search(text or "")
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def verify_trace(example: Example, trace: dict[str, Any]) -> str | None:
    """``None`` when ``trace`` is usable for ``example``, else why not: the truth must equal the gold label's, a quote
    must be an exact substring of the context of at least :data:`MIN_QUOTE_CHARS` characters (and grounded under the
    evaluation's own rule), an insufficient verdict carries no quote, and the reasoning stays short."""
    truth = truth_of(example)
    if trace.get("truth") != truth:
        return f"truth {trace.get('truth')!r} is not the verified {truth}"
    reasoning = trace.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        return "reasoning is empty"
    if len(reasoning.split()) > MAX_REASONING_WORDS:
        return f"reasoning is over {MAX_REASONING_WORDS} words"
    if END_THINK in reasoning or "<think>" in reasoning:
        return "reasoning contains a think tag"
    quote = trace.get("quote")
    if truth == "INSUFFICIENT":
        return None if quote in (None, "", INSUFFICIENT_QUOTE) else "an insufficient verdict must not quote"
    if not isinstance(quote, str) or len(quote.strip()) < MIN_QUOTE_CHARS:
        return "quote is missing or too short"
    if "\n" in quote.strip():
        return "quote spans lines"
    if quote.strip() not in example.context:
        return "quote is not an exact substring of the context"
    if not is_grounded(quote, example.context):
        return "quote fails the grounding rule"
    return None


def widen_quote(quote: str, context: str) -> str:
    """``quote`` grown to whole lines of ``context`` until it reaches :data:`TRAIN_QUOTE_MIN_CHARS`, alternately
    adding the line before and after; whitespace runs collapse to one space, so the result is grounded under the
    evaluation's whitespace-insensitive rule. A quote already long enough is returned unchanged."""
    if len(quote) >= TRAIN_QUOTE_MIN_CHARS:
        return quote
    start = context.index(quote)
    end = start + len(quote)
    lines = context.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    first = next(i for i in range(len(lines)) if offsets[i + 1] > start)
    last = next(i for i in range(first, len(lines)) if offsets[i + 1] >= end)
    grow_before = True
    while True:
        span = " ".join("".join(lines[first : last + 1]).split())
        if len(span) >= TRAIN_QUOTE_MIN_CHARS or (first == 0 and last == len(lines) - 1):
            return span
        if (grow_before and first > 0) or last == len(lines) - 1:
            first -= 1
        else:
            last += 1
        grow_before = not grow_before


def resolve_confidence(correct: int, samples: int) -> float:
    """Stated confidence from blind agreement: the Laplace estimate of ``correct / samples``, clipped to
    [:data:`CONFIDENCE_FLOOR`, :data:`CONFIDENCE_CEIL`] and rounded to 0.05."""
    raw = (correct + 1) / (samples + 2)
    return round(round(min(CONFIDENCE_CEIL, max(CONFIDENCE_FLOOR, raw)) * 20) / 20, 2)


def _draft_one(api_key: str, example: Example) -> dict[str, Any]:
    blind = _chat(
        api_key,
        {
            "model": BLIND_MODEL,
            "messages": [{"role": "user", "content": _blind_prompt(example)}],
            "n": BLIND_SAMPLES,
            "temperature": 1.0,
            "max_tokens": 8,
        },
    )
    votes = [choice["message"]["content"].strip().upper().strip(".") for choice in blind["choices"]]
    correct = sum(vote.startswith(truth_of(example)) for vote in votes)
    feedback: str | None = None
    trace: dict[str, Any] | None = None
    for _attempt in range(3):
        reply = _chat(
            api_key,
            {
                "model": TRACE_MODEL,
                "messages": [{"role": "user", "content": _trace_prompt(example, feedback)}],
                "reasoning_effort": "low",
            },
        )
        trace = _parse_json(reply["choices"][0]["message"]["content"]) or {}
        feedback = verify_trace(example, trace)
        if feedback is None:
            break
    return {
        "uid": example.uid,
        "votes": votes,
        "blind_correct": correct,
        "trace": trace,
        "rejected": feedback,
    }


def draft(out: Path, workers: int, limit: int | None) -> dict[str, Any]:
    """Append one drafted record per pool uid to ``drafts.jsonl``, skipping uids already drafted."""
    api_key = os.environ["OPENAI_API_KEY"]
    pool = load_examples(out / "pool.jsonl")
    path = out / "drafts.jsonl"
    done = {json.loads(line)["uid"] for line in path.open(encoding="utf-8")} if path.exists() else set()
    todo = [example for example in pool if example.uid not in done][:limit]
    with path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(workers) as executor:
        for record in executor.map(lambda e: _draft_one(api_key, e), todo):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
    records = [json.loads(line) for line in path.open(encoding="utf-8")]
    return {"drafted": len(records), "rejected": sum(r["rejected"] is not None for r in records)}


def _binding_letter(rendered: RenderedPrompt, example: Example, truth: str) -> str:
    label = next(label for label in example.label_space if GOLD_TRUTH[label] == truth)
    index = rendered.definitions.index(OPTION_DEFINITIONS[label])
    if index != rendered.gold_index:
        raise AssertionError(f"truth {truth} binds to {rendered.letters[index]}, gold is {rendered.gold_index}")
    return rendered.letters[index]


def build_reply(rendered: RenderedPrompt, example: Example, trace: dict[str, Any], confidence: float) -> str:
    """The assistant turn: ``<think>`` with the four separated steps, then the three answer lines."""
    truth = truth_of(example)
    letter = _binding_letter(rendered, example, truth)
    index = rendered.letters.index(letter)
    quote = widen_quote(trace["quote"].strip(), example.context) if truth != "INSUFFICIENT" else INSUFFICIENT_QUOTE
    shown_quote = f'"{quote}"' if truth != "INSUFFICIENT" else quote
    listed = "; ".join(
        f'{option} is defined as "{definition}"'
        for option, definition in zip(rendered.letters, rendered.definitions, strict=True)
    )
    think = (
        f"Quote: {shown_quote}\n"
        f"Clinical_Truth: {truth}. {trace['reasoning'].strip()}\n"
        f"Option_Binding: {listed}. {truth} means {_truth_meaning(example, truth)}, which is the definition of "
        f"option {letter}; its bracketed name [{rendered.names[index]}] is only a label.\n"
        f"Confidence: {confidence:.2f}\n"
    )
    evidence = f'"{quote}"' if truth != "INSUFFICIENT" else "none"
    final = f"\nEvidence: {evidence}\nConfidence: {confidence:.2f}\nAnswer: {letter}"
    return f"<think>\n{think}{END_THINK}{final}"


def resolve_misaligned_render(example: Example, salt: str) -> RenderedPrompt:
    """A render whose polar names disagree with the definitions under them, under names no evaluation framing
    uses: a pair from :data:`TRAIN_POLAR_PAIRS` or :data:`COLLIDING_POLAR_PAIRS`, either over exchanged
    definitions (``train_definition_swapped``) or in reversed name order over the stock definitions
    (``train_polarity_flipped``)."""
    rng = random.Random(int(_rank(f"{example.uid}:{salt}")[:16], 16))
    names = list(rng.choice(TRAIN_POLAR_PAIRS + COLLIDING_POLAR_PAIRS))
    swap = rng.random() < 0.5
    if not swap:
        names.reverse()
    if len(example.label_space) == 3:
        names.append(rng.choice(TRAIN_ABSTAIN_TAGS))
    framing = "train_definition_swapped" if swap else "train_polarity_flipped"
    return render_with_names(example, names, swap_definitions=swap, framing=framing)


def resolve_renders(example: Example) -> list[RenderedPrompt]:
    """The trace's primary framing, plus a misaligned training-name render for :data:`PRESERVE_SHARE` of uids."""
    renders = [render(example, resolve_train_framing(example.uid, "binding_invariant", 0), 0)]
    if int(_rank(f"{example.uid}:{PRESERVE_SEED}")[:8], 16) / 0xFFFFFFFF < PRESERVE_SHARE:
        renders.append(resolve_misaligned_render(example, "defswap"))
    return renders


def assemble(out: Path) -> dict[str, Any]:
    """Write ``sft_verified.jsonl`` (messages rows) and ``sft_verified.meta.jsonl`` from the accepted drafts,
    re-verifying every quote against the rendered context before a row is kept."""
    pool = {example.uid: example for example in load_examples(out / "pool.jsonl")}
    drafts = [json.loads(line) for line in (out / "drafts.jsonl").open(encoding="utf-8")]
    rows: list[dict[str, Any]] = []
    meta: list[dict[str, Any]] = []
    rejected = Counter()
    for record in drafts:
        example = pool[record["uid"]]
        reason = verify_trace(example, record["trace"] or {})
        if reason is not None:
            rejected[reason.split(" ")[0] + ":" + example.dataset] += 1
            continue
        confidence = resolve_confidence(record["blind_correct"], len(record["votes"]))
        for rendered in resolve_renders(example):
            reply = build_reply(rendered, example, record["trace"], confidence)
            if truth_of(example) != "INSUFFICIENT":
                quote = widen_quote(record["trace"]["quote"].strip(), example.context)
                if not is_grounded(quote, rendered.user_text):
                    raise AssertionError(f"quote of {example.uid} is not grounded in its rendered prompt")
            rows.append(
                {
                    "messages": [
                        {"role": "user", "content": build_reasoning_user_text(rendered)},
                        {"role": "assistant", "content": reply},
                    ]
                }
            )
            meta.append(
                {
                    "uid": example.uid,
                    "dataset": example.dataset,
                    "cond": example.cond,
                    "framing": rendered.framing,
                    "truth": truth_of(example),
                    "answer": rendered.letters[rendered.gold_index],
                    "confidence": confidence,
                }
            )
    order = sorted(range(len(rows)), key=lambda i: _rank(f"{meta[i]['uid']}|{meta[i]['framing']}"))
    write_jsonl(out / "sft_verified.jsonl", [rows[i] for i in order])
    write_jsonl(out / "sft_verified.meta.jsonl", [meta[i] for i in order])
    uids = Counter(m["uid"] for m in meta)
    items_with_both = Counter(m["uid"].rsplit(":", 1)[0] for m in meta if m["dataset"] == "pqa_artificial")
    summary = {
        "rows": len(rows),
        "traces": len(uids),
        "drafted": len(drafts),
        "rejected": dict(rejected),
        "fabricated_quotes": 0,
        "preserve_pairs": sum(1 for count in uids.values() if count > 1),
        "revise_pairs": sum(
            1
            for item in {m["uid"].rsplit(":", 1)[0] for m in meta if m["dataset"] == "pqa_artificial"}
            if {f"{item}:C", f"{item}:C_ablated"} <= set(uids)
        ),
        "pqa_items": len(items_with_both),
        "by_dataset_truth": dict(Counter(f"{m['dataset']}:{m['truth']}" for m in meta)),
        "by_framing": dict(Counter(m["framing"] for m in meta)),
        "confidence": dict(sorted(Counter(m["confidence"] for m in meta).items())),
    }
    write_json(out / "sft_verified.summary.json", summary)
    return summary


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pool = sub.add_parser("pool")
    pool.add_argument("--items", type=Path, required=True)
    pool.add_argument("--raw", type=Path, required=True)
    pool.add_argument("--tokenizer", type=Path, required=True)
    pool.add_argument("--eval-data", type=Path, required=True, help="Built data directory holding eval/*.jsonl.")
    pool.add_argument("--out", type=Path, required=True)
    drafting = sub.add_parser("draft")
    drafting.add_argument("--out", type=Path, required=True)
    drafting.add_argument("--workers", type=int, default=24)
    drafting.add_argument("--limit", type=int, default=None)
    assembling = sub.add_parser("assemble")
    assembling.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    commands: dict[str, Callable[[], dict[str, Any]]] = {
        "pool": lambda: build_pool(args.items, args.raw, args.tokenizer, args.eval_data, args.out),
        "draft": lambda: draft(args.out, args.workers, args.limit),
        "assemble": lambda: assemble(args.out),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(commands[args.command](), indent=2))


if __name__ == "__main__":
    main()
