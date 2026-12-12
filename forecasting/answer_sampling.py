"""G episodes per item of :mod:`forecasting.answer_rows` (a pilot question or a tool history), sampled on a local
vLLM server from the base model or ``--adapter``.

``python -m forecasting.answer_sampling --items ITEMS --news-db ARCHIVE --out SAMPLED``. Kept apart from the row
builder so the serving image needs none of its dataset dependencies.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from forecasting import agent, generate, prompts, search_env
from forecasting.news_archive import NewsArchive

logger = logging.getLogger(__name__)


def sample(args: argparse.Namespace) -> dict[str, Any]:
    """Serve the model and sample ``--completions`` episodes per item; write the items with their episodes."""
    items = generate.read_jsonl(args.items)
    items = items[: args.limit] if args.limit else items
    news = NewsArchive(args.news_db)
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
        max_model_len=agent.EPISODE_MODEL_LEN,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        loras={args.lora_name: adapter} if adapter else None,
        tensor_parallel_size=args.tensor_parallel_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )
    sampling = agent.Sampling(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        timeout=args.request_timeout,
    )
    jobs = [
        {
            "key": f"{item['id']}\n{index}",
            "model": model,
            "messages": item["messages"],
            "archive": search_env.build_archive(item, news),
            "seed": generate.sample_seed(item["id"], index, args.run_seed),
            **item["budget"],
        }
        for item in items
        for index in range(args.completions)
    ]
    boot_started = time.monotonic()
    with generate.VllmServer(
        command, port=args.port, log_path=args.out.with_suffix(".vllm.log"), boot_timeout=args.boot_timeout
    ) as server:
        started = time.monotonic()
        episodes, errors = agent.complete_episodes(
            server.base_url,
            jobs,
            workers=args.workers,
            deadline=started + args.max_generation_seconds,
            sampling=sampling,
        )
        seconds = time.monotonic() - started
    # vLLM counts no reasoning tokens for this reasoning parser, so they are counted here.
    for episode in episodes.values():
        counts = [
            len(tokenizer.encode(message["reasoning_content"] or "", add_special_tokens=False))
            for message in episode["messages"]
            if message["role"] == "assistant"
        ]
        episode["reasoning_tokens"] = sum(counts)
        episode["answer_reasoning_tokens"] = counts[-1]
    sampled = []
    for item in items:
        group = [episodes.get(f"{item['id']}\n{index}") for index in range(args.completions)]
        if None not in group:
            sampled.append({**item, "episodes": group})
    if len(sampled) * 10 < len(items) * 9:
        raise RuntimeError(f"only {len(sampled)} of {len(items)} items completed:\n" + "\n".join(errors[:8]))
    generate.write_jsonl(args.out, sampled)
    stats = {
        "items": len(items),
        "adapter": adapter,
        "sampled": len(sampled),
        "episodes": len(jobs),
        "boot_seconds": round(started - boot_started, 1),
        "generation_seconds": round(seconds, 1),
        "errors": errors[:20],
    }
    sys.stdout.write(json.dumps(stats) + "\n")
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--news-db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--completions", type=int, default=generate.DEFAULT_COMPLETIONS)
    parser.add_argument("--max-tokens", type=int, default=generate.DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=generate.DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=generate.DEFAULT_TOP_P)
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=256)
    parser.add_argument("--model", default=generate.MODEL_ID)
    parser.add_argument("--revision", default=generate.MODEL_REVISION)
    parser.add_argument("--template", type=Path, default=generate.CHAT_TEMPLATE)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--served-model-name", default=generate.MODEL_ID)
    parser.add_argument("--lora-name", default=generate.LORA_NAME)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-num-batched-tokens", type=int, default=0)
    parser.add_argument("--reasoning-effort", default=prompts.REASONING_EFFORT)
    parser.add_argument("--max-generation-seconds", type=float, default=3000)
    parser.add_argument("--boot-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sample(parse_args(argv))


if __name__ == "__main__":
    main()
