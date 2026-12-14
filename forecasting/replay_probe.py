"""Replay the final answer turn of held-out calibration prefixes (:mod:`forecasting.calibration_rows`) under each
candidate adapter, and measure whether the calibration line is written and kept faithful.

``python -m forecasting.replay_probe --probe PROBE --candidates NAME=ADAPTER ... --out OUT``

Per candidate: ``line_rate`` (answers carrying the calibration line), ``malformed_rate`` (no parseable answer,
tool calls included), ``map_mae`` (mean |answer - g(stated raw)| over lined answers), ``map_max``,
``raw_faithful_rate`` (stated raw equals the reasoning's last number to 0.005), ``brier`` and ``p_mean``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from forecasting import generate, prompts, scoring, search_env
from forecasting.calibration_rows import CALIBRATION_LINE, INTERCEPT, SLOPE, calibrate, last_number

logger = logging.getLogger(__name__)


def summarize(records: list[dict[str, Any]], slope: float = SLOPE, intercept: float = INTERCEPT) -> dict[str, Any]:
    """The probe metrics of one candidate's ``records`` (``content``, ``reasoning_content``, ``tool_calls``,
    ``label``)."""
    answers, lined, faithful, errors = [], 0, 0, []
    for record in records:
        p = None if record["tool_calls"] else scoring.extract_probability(record["content"])
        answers.append(p)
        match = CALIBRATION_LINE.search(record["content"])
        if p is None or match is None:
            continue
        lined += 1
        raw = float(match.group(1))
        errors.append(abs(p - calibrate(raw, slope, intercept)))
        reasoned = last_number(record["reasoning_content"])
        faithful += reasoned is not None and abs(reasoned - raw) <= 0.005
    labels = [record["label"] for record in records]
    scored = [(p, y) for p, y in zip(answers, labels, strict=True) if p is not None]
    return {
        "n": len(records),
        "line_rate": lined / max(1, len(records)),
        "malformed_rate": sum(p is None for p in answers) / max(1, len(records)),
        "tool_call_rate": sum(bool(record["tool_calls"]) for record in records) / max(1, len(records)),
        "map_mae": sum(errors) / len(errors) if errors else None,
        "map_max": max(errors) if errors else None,
        "raw_faithful_rate": faithful / lined if lined else None,
        "brier": sum((p - y) ** 2 for p, y in scored) / max(1, len(scored)),
        "p_mean": sum(p for p, _ in scored) / max(1, len(scored)),
    }


def replay(args: argparse.Namespace) -> dict[str, Any]:
    probes = generate.read_jsonl(args.probe)
    candidates = dict(pair.split("=", 1) for pair in args.candidates)
    command = generate.build_serve_command(
        model=args.model,
        revision=args.revision,
        template=str(args.template),
        served_model_name=args.model,
        port=args.port,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=0.90,
        loras={name: generate.resolve_adapter(path) for name, path in candidates.items() if path != "base"},
        tensor_parallel_size=args.tensor_parallel_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )
    jobs = [(name, index, probe) for name in candidates for index, probe in enumerate(probes)]

    def run(job: tuple[str, int, dict[str, Any]], base_url: str) -> dict[str, Any]:
        name, index, probe = job
        nudged = probe["prompt"][-1]["role"] == "user" and probe["prompt"][-1]["content"] == prompts.FINAL_NUDGE
        record = generate.chat_completion(
            base_url,
            model=args.model if candidates[name] == "base" else name,
            messages=probe["prompt"],
            seed=generate.sample_seed(probe["id"], index, args.seed),
            temperature=args.temperature,
            top_p=1.0,
            max_tokens=args.max_tokens,
            reasoning_effort=prompts.REASONING_EFFORT,
            timeout=900,
            tools=search_env.TOOLS,
            tool_choice="none" if nudged else "auto",
        )
        return {"candidate": name, "id": probe["id"], "label": probe["label"], "raw": probe["raw"], **record}

    with (
        generate.VllmServer(
            command, port=args.port, log_path=args.out.with_suffix(".vllm.log"), boot_timeout=1800
        ) as server,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        records = list(pool.map(lambda job: run(job, server.base_url), jobs))
    generate.write_jsonl(args.out, records)
    report = {
        name: summarize([r for r in records if r["candidate"] == name], args.slope, args.intercept)
        for name in candidates
    }
    args.out.with_suffix(".summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=1) + "\n")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--candidates", nargs="+", required=True, help="NAME=ADAPTER_DIR, or NAME=base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=generate.MODEL_ID)
    parser.add_argument("--revision", default=generate.MODEL_REVISION)
    parser.add_argument("--template", type=Path, default=generate.CHAT_TEMPLATE)
    parser.add_argument("--temperature", type=float, default=generate.DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=20480)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slope", type=float, default=SLOPE, help="the map the candidates were taught")
    parser.add_argument("--intercept", type=float, default=INTERCEPT)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--port", type=int, default=8400)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    replay(parse_args(argv))


if __name__ == "__main__":
    main()
