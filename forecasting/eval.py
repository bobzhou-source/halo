"""One-command forecast eval, and the cluster-bootstrap comparison of two result files.

``python forecasting/eval.py --model meta-models/Muse-Glimmer-30B --data DATA --split test --seeds 0 1 2 --out DIR``

starts vLLM, draws one completion per item per seed, and writes metrics plus per-item predictions.
``--compare base.json trained.json [--control control.json]`` prints paired cluster-bootstrap diffs.
The output directory must sit outside this repo. No extra packages are installed: scoring is already
in the checkout and vLLM is already in the image.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import logging
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_METRICS = ("brier", "log_score", "ece", "reliability", "resolution", "uncertainty")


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
def _scoring() -> Any:
    return importlib.import_module("forecasting.scoring")


def reject_repo_output(path: Path) -> None:
    """Refuse an output directory inside the checkout. Metrics belong next to the run, not the code."""
    resolved = path.resolve()
    root = _ROOT.resolve()
    if resolved == root or root in resolved.parents:
        raise SystemExit(f"--out {path} is inside the repo; write it outside the checkout")


def load_forecast_rows(source: str, split: str, limit: int = 0) -> list[dict[str, Any]]:
    """Local JSONL or a Hub dataset, filtered to ``split``, with id and a 0/1 label."""
    rows = _load_table(source, split)
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"no rows in {source!r} for split {split!r}")
    generate = _generate()
    checked = []
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"row id must be a non-empty string, got {row.get('id')!r}")
        if "label" not in row:
            raise ValueError(f"row {row['id']!r} has no label")
        checked.append({**row, "label": generate.coerce_label(row["label"])})
    return checked


def _load_table(source: str, split: str) -> list[dict[str, Any]]:
    path = Path(source)
    if path.exists():
        return _generate().select_split(_generate().read_jsonl(path), split)
    return _load_hub(source, split)


def _load_hub(spec: str, split: str) -> list[dict[str, Any]]:
    repo, separator, config = spec.partition(":")
    if not separator:
        config = ""
    try:
        datasets = importlib.import_module("datasets")
    except ImportError:
        datasets = None
    if datasets is not None:
        if config:
            loaded = datasets.load_dataset(repo, config, split=split)
        else:
            loaded = datasets.load_dataset(repo, split=split)
        return [dict(row) for row in loaded]
    return _load_datasets_server(repo, config, split)


def _load_datasets_server(dataset: str, config: str, split: str) -> list[dict[str, Any]]:
    chosen = config or _server_config(dataset, split)
    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        query = urllib.parse.urlencode(
            {"dataset": dataset, "config": chosen, "split": split, "offset": offset, "length": 100}
        )
        payload = _get_json(f"https://datasets-server.huggingface.co/rows?{query}")
        batch = payload.get("rows") or []
        if not batch:
            break
        rows.extend(item["row"] for item in batch)
        offset += len(batch)
        if len(batch) < 100:
            break
    if not rows:
        raise RuntimeError(
            f"could not read hub dataset {dataset!r} config {chosen!r} split {split!r}. Pass a local jsonl."
        )
    return rows


def _server_config(dataset: str, split: str) -> str:
    payload = _get_json(
        "https://datasets-server.huggingface.co/splits?" + urllib.parse.urlencode({"dataset": dataset})
    )
    configs = []
    for item in payload.get("splits") or []:
        if item.get("split") == split and item.get("config"):
            configs.append(item["config"])
    if not configs:
        raise RuntimeError(f"datasets-server has no config of {dataset!r} with split {split!r}")
    for preferred in ("default", "main", "all"):
        if preferred in configs:
            return preferred
    return configs[0]


def _get_json(url: str) -> dict[str, Any]:
    headers = {"User-Agent": "ftmeta-eval"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} for {url}: {detail}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected a JSON object from {url}")
    return payload


def score_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Brier, log score, ECE, Murphy, and the malformed rate. Missing probabilities score as 0.5."""
    if not predictions:
        raise ValueError("no predictions to score")
    scoring = _scoring()
    probabilities = [row["probability"] for row in predictions]
    outcomes = [row["label"] for row in predictions]
    murphy = scoring.murphy_decomposition(probabilities, outcomes)
    return {
        "n": len(predictions),
        "brier": scoring.brier(probabilities, outcomes),
        "log_score": scoring.log_score(probabilities, outcomes),
        "ece": scoring.ece(probabilities, outcomes),
        "malformed_rate": scoring.malformed_rate(probabilities),
        "murphy": {
            "reliability": murphy.reliability,
            "resolution": murphy.resolution,
            "uncertainty": murphy.uncertainty,
        },
    }


def _prediction_key(row: dict[str, Any]) -> tuple[str, int]:
    return (row["id"], int(row["seed"]))


def _align(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("predictions"), list):
        raise ValueError(f"{path} must be a metrics JSON object with a predictions list")
    rows = sorted(payload["predictions"], key=_prediction_key)
    if not rows:
        raise ValueError(f"{path} has no predictions")
    return rows


def compare_results(
    base_path: Path,
    trained_path: Path,
    control_path: Path | None = None,
    *,
    n_resamples: int | None = None,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Paired cluster bootstrap of trained minus base, and diff-in-diff when a control file is given."""
    base = _align(base_path)
    trained = _align(trained_path)
    control = _align(control_path) if control_path is not None else None
    if [_prediction_key(row) for row in base] != [_prediction_key(row) for row in trained]:
        raise ValueError("base and trained predictions do not have the same ids and seeds")
    if [row["label"] for row in base] != [row["label"] for row in trained]:
        raise ValueError("base and trained labels do not match")
    if control is not None:
        if [_prediction_key(row) for row in base] != [_prediction_key(row) for row in control]:
            raise ValueError("control predictions do not have the same ids and seeds as base")
        if [row["label"] for row in base] != [row["label"] for row in control]:
            raise ValueError("control labels do not match base")
    scoring = _scoring()
    resamples = scoring.N_BOOTSTRAP if n_resamples is None else n_resamples
    ids = [row["id"] for row in base]
    outcomes = [row["label"] for row in base]
    base_p = [row["probability"] for row in base]
    trained_p = [row["probability"] for row in trained]
    control_p = [row["probability"] for row in control] if control is not None else None
    paired = {
        metric: _boot_dict(_paired(scoring, metric, base_p, trained_p, outcomes, ids, resamples, rng_seed))
        for metric in _METRICS
    }
    paired["malformed_rate"] = {
        "diff": scoring.malformed_rate(trained_p) - scoring.malformed_rate(base_p),
    }
    report: dict[str, Any] = {"paired": paired, "n": len(base), "n_resamples": resamples}
    if control_p is not None:
        report["diff_in_diff"] = {
            metric: _boot_dict(
                scoring.diff_in_diff_cluster_bootstrap(
                    base_p,
                    trained_p,
                    control_p,
                    outcomes,
                    ids,
                    metric=metric,
                    n_resamples=resamples,
                    rng_seed=rng_seed,
                )
            )
            for metric in _METRICS
        }
        report["diff_in_diff"]["malformed_rate"] = {
            "diff": paired["malformed_rate"]["diff"]
            - (scoring.malformed_rate(control_p) - scoring.malformed_rate(base_p)),
        }
    return report


def _paired(
    scoring: Any, metric: str, base: list, trained: list, outcomes: list, ids: list, n_resamples: int, rng_seed: int
) -> Any:
    return scoring.paired_cluster_bootstrap(
        base, trained, outcomes, ids, metric=metric, n_resamples=n_resamples, rng_seed=rng_seed
    )


def _boot_dict(result: Any) -> dict[str, Any]:
    return {
        "mean_diff": result.mean_diff,
        "ci95": [result.ci95[0], result.ci95[1]],
        "p_value": result.p_value,
        "n_clusters": result.n_clusters,
        "n_resamples": result.n_resamples,
    }


def format_comparison(report: dict[str, Any]) -> str:
    """One line per metric: the difference, its interval, and the two-sided p-value."""
    lines = [_format_block("paired", report["paired"])]
    if "diff_in_diff" in report:
        lines.append(_format_block("diff_in_diff", report["diff_in_diff"]))
    return "\n".join(lines) + "\n"


def _format_block(title: str, block: dict[str, Any]) -> str:
    lines = []
    for metric, stats in block.items():
        prefix = metric if title == "paired" else f"{title} {metric}"
        if "p_value" in stats:
            low, high = stats["ci95"]
            lines.append(
                f"{prefix} mean_diff={stats['mean_diff']:.6f} ci95=[{low:.6f}, {high:.6f}] "
                f"p={stats['p_value']:.6f} n_clusters={stats['n_clusters']}"
            )
        else:
            lines.append(f"{prefix} diff={stats['diff']:.6f}")
    return "\n".join(lines)


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Start vLLM, sample one completion per item per seed, score, and write the output directory."""
    generate = _generate()
    rows = load_forecast_rows(args.data, args.split, args.limit)
    builder, used_throwaway = generate.message_builder(args.allow_throwaway_prompt)
    effort = args.reasoning_effort or generate.default_reasoning_effort()
    prepared = []
    for row in rows:
        messages = generate.validate_messages(builder(row), row["id"])
        prepared.append((row, messages))
    template = args.template or (_ROOT / generate.CHAT_TEMPLATE)
    tokenizer = generate.load_tokenizer(args.model, args.revision, template)
    if not args.skip_template_check:
        generate.render_probe(tokenizer)
    longest = max(generate.count_prompt_tokens(tokenizer, messages, effort) for _, messages in prepared)
    adapter = generate.resolve_adapter(args.adapter) if args.adapter else ""
    request_model = args.lora_name if adapter else args.served_model_name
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
    jobs = []
    for seed in args.seeds:
        for row, messages in prepared:
            jobs.append(
                {
                    "key": f"{row['id']}\n{seed}",
                    "messages": messages,
                    "model": request_model,
                    "seed": generate.request_seed(row["id"], 0, seed, per_sample=False),
                }
            )
    log_path = args.out / "vllm.log"
    started = time.monotonic()
    with generate.VllmServer(command, port=args.port, log_path=log_path, boot_timeout=args.boot_timeout) as server:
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
        raise RuntimeError(f"eval incomplete ({len(results)}/{len(jobs)}). errors:\n" + "\n".join(errors[:12]))
    scoring = _scoring()
    predictions = []
    for seed in args.seeds:
        for row, _messages in prepared:
            record = results[f"{row['id']}\n{seed}"]
            content = record["content"]
            predictions.append(
                {
                    "id": row["id"],
                    "seed": seed,
                    "label": row["label"],
                    "probability": scoring.extract_probability(content),
                    "content": content,
                    "reasoning_content": record["reasoning_content"],
                    "finish_reason": record["finish_reason"],
                    "prompt_tokens": record["prompt_tokens"],
                    "completion_tokens": record["completion_tokens"],
                    "model": request_model,
                }
            )
    metrics = score_predictions(predictions)
    payload = {
        **metrics,
        "model": args.model,
        "revision": args.revision,
        "adapter": adapter,
        "data": args.data,
        "split": args.split,
        "seeds": list(args.seeds),
        "reasoning_effort": effort,
        "throwaway_prompt": used_throwaway,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seconds": round(time.monotonic() - started, 3),
        "predictions": predictions,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    generate.write_jsonl(args.out / "predictions.jsonl", predictions)
    summary = {key: value for key, value in payload.items() if key != "predictions"}
    sys.stdout.write(json.dumps(summary) + "\n")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The eval command, or ``--compare`` of two metrics files."""
    generate = _generate()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=generate.MODEL_ID)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--data", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BASE", "TRAINED"))
    parser.add_argument("--control", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=generate.DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=generate.DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=generate.DEFAULT_TOP_P)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--revision", default=generate.MODEL_REVISION)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--served-model-name", default=generate.MODEL_ID)
    parser.add_argument("--lora-name", default=generate.LORA_NAME)
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--allow-throwaway-prompt", action="store_true")
    parser.add_argument("--skip-template-check", action="store_true")
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--boot-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--max-seconds", type=float, default=5400)
    parser.add_argument("--n-resamples", type=int)
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = [0, 1, 2]
    if args.control and not args.compare:
        parser.error("--control requires --compare")
    if args.compare and (args.data or args.out):
        parser.error("pass either --compare or --data/--out, not both")
    if args.compare:
        return args
    if not args.data or args.out is None:
        parser.error("--data and --out are required unless --compare is set")
    if any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must be >= 0")
    reject_repo_output(args.out)
    return args


def main(argv: list[str] | None = None) -> None:
    """Score a model, or print a cluster-bootstrap comparison."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.compare:
        report = compare_results(args.compare[0], args.compare[1], args.control, n_resamples=args.n_resamples)
        sys.stdout.write(format_comparison(report))
        return
    run_eval(args)


if __name__ == "__main__":
    main()
