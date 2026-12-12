"""One-command forecast eval, and the cluster-bootstrap comparison of two result files.

``python -m forecasting.eval --data DATA --split test --seeds 0 1 2 --out DIR [--adapter A]`` samples one completion
per item per seed on vLLM, or on transformers where vLLM is absent, and writes metrics plus predictions outside the
repo. ``--candidates NAME=PATH ...`` scores several adapters on one vLLM server; ``--backend openrouter --model M``
scores a hosted model on the same prompts. ``--compare base.json trained.json [--control control.json]`` prints paired cluster-bootstrap diffs.
"""

from __future__ import annotations

import argparse
import importlib.util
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

from forecasting import agent, generate, prompts, scoring, search_env
from forecasting.news_archive import NewsArchive

logger = logging.getLogger(__name__)

_METRICS = ("brier", "log_score", "ece", "reliability", "resolution", "uncertainty")


def reject_repo_output(path: Path) -> None:
    """Refuse an output directory inside the checkout. Metrics belong next to the run, not the code."""
    resolved = path.resolve()
    root = generate.REPO_ROOT.resolve()
    if resolved == root or root in resolved.parents:
        raise SystemExit(f"--out {path} is inside the repo; write it outside the checkout")


def load_forecast_rows(source: str, split: str, limit: int = 0) -> list[dict[str, Any]]:
    """Local JSONL or a Hub dataset, filtered to ``split``, with id and a 0/1 label."""
    rows = _load_table(source, split)
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"no rows in {source!r} for split {split!r}")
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
        return generate.select_split(generate.read_jsonl(path), split)
    return load_hub(source, split)


def load_hub(spec: str, split: str) -> list[dict[str, Any]]:
    """Rows of a Hub dataset given as ``repo`` or ``repo:config``, through ``datasets`` or the datasets-server API."""
    repo, separator, config = spec.partition(":")
    if not separator:
        config = ""
    try:
        import datasets  # noqa: PLC0415  (absent from the vLLM image)
    except ImportError:
        return _load_datasets_server(repo, config, split)
    return [dict(row) for row in datasets.load_dataset(repo, config or None, split=split)]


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
    resamples = scoring.N_BOOTSTRAP if n_resamples is None else n_resamples
    ids = [row["id"] for row in base]
    outcomes = [row["label"] for row in base]
    base_p = [row["probability"] for row in base]
    trained_p = [row["probability"] for row in trained]
    control_p = [row["probability"] for row in control] if control is not None else None
    paired = {
        metric: _boot_dict(_paired(metric, base_p, trained_p, outcomes, ids, resamples, rng_seed))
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


def _paired(metric: str, base: list, trained: list, outcomes: list, ids: list, n_resamples: int, rng_seed: int) -> Any:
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


OPENROUTER_URL = "https://openrouter.ai/api/v1"


def resolve_backend(requested: str) -> str:
    """``vllm``, ``hf`` or ``openrouter``. ``auto`` takes vLLM where it is installed."""
    if requested != "auto":
        return requested
    return "vllm" if importlib.util.find_spec("vllm") is not None else "hf"


def _jobs(
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    seeds: list[int],
    models: list[str],
    search: bool,
    news_db: Path | None,
) -> list[dict[str, Any]]:
    news = NewsArchive(news_db) if news_db else None
    archives = {row["id"]: search_env.build_archive(row, news) for row, _ in prepared} if search else {}
    return [
        {
            "key": f"{model}\n{row['id']}\n{seed}",
            "messages": messages,
            "model": model,
            "seed": generate.request_seed(row["id"], 0, seed, per_sample=False),
            **({"archive": archives[row["id"]]} if search else {}),
        }
        for model in models
        for seed in seeds
        for row, messages in prepared
    ]


def _complete(args: argparse.Namespace, base_url: str, jobs: list[dict[str, Any]], api_key: str = "") -> dict:
    deadline = time.monotonic() + args.max_seconds
    attempts = 8 if api_key else 3
    if args.search:
        sampling = agent.Sampling(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout=args.request_timeout,
            api_key=api_key,
            attempts=attempts,
        )
        results, errors = agent.complete_episodes(
            base_url, jobs, workers=args.workers, deadline=deadline, sampling=sampling
        )
    else:
        results, errors = generate.complete_jobs(
            base_url,
            jobs,
            workers=args.workers,
            deadline=deadline,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout=args.request_timeout,
            api_key=api_key,
            attempts=attempts,
        )
    if errors or len(results) != len(jobs):
        raise RuntimeError(f"eval incomplete ({len(results)}/{len(jobs)}). errors:\n" + "\n".join(errors[:12]))
    return results


def _sample_vllm(
    args: argparse.Namespace,
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    tokenizer: Any,
    loras: dict[str, str],
    models: list[str],
) -> dict[str, dict[str, Any]]:
    longest = max(
        len(generate.prompt_token_ids(tokenizer, messages, args.reasoning_effort)) for _, messages in prepared
    )
    model_len = agent.EPISODE_MODEL_LEN if args.search else generate.context_length(longest, args.max_tokens)
    command = generate.build_serve_command(
        model=args.model,
        revision=args.revision,
        template=str(args.template),
        served_model_name=args.served_model_name,
        port=args.port,
        max_model_len=model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        loras=loras,
    )
    log_path = args.out / "vllm.log"
    with generate.VllmServer(command, port=args.port, log_path=log_path, boot_timeout=args.boot_timeout) as server:
        results = _complete(args, server.base_url, _jobs(prepared, args.seeds, models, args.search, args.news_db))
    # vLLM counts no reasoning tokens for this reasoning parser (it reports 0 or none), so they are counted here.
    for record in results.values():
        record["reasoning_tokens"] = sum(
            len(tokenizer.encode(text, add_special_tokens=False)) for text in _reasoning_texts(record) if text
        )
    return results


def _reasoning_texts(record: dict[str, Any]) -> list[str]:
    """Every turn's reasoning: an episode's assistant turns, or the one completion's."""
    if "messages" in record:
        return [message["reasoning_content"] for message in record["messages"] if message["role"] == "assistant"]
    return [record["reasoning_content"]]


def usage_summary(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean output and reasoning tokens and, for tool episodes, calls per question, the forced-answer rate and the
    episode wall time under the eval's concurrency."""
    count = len(predictions)
    summary: dict[str, Any] = {"completion_tokens_mean": sum(row["completion_tokens"] for row in predictions) / count}
    reasoning = [row.get("reasoning_tokens") for row in predictions]
    if None not in reasoning:
        summary["reasoning_tokens_mean"] = sum(reasoning) / count
    if "tool_calls" in predictions[0]:
        summary["tool_calls_mean"] = sum(row["tool_calls"] for row in predictions) / count
        summary["no_tool_rate"] = sum(not row["tool_calls"] for row in predictions) / count
        summary["forced_rate"] = sum(row["forced"] for row in predictions) / count
        summary["turns_mean"] = sum(row["turns"] for row in predictions) / count
        summary["episode_seconds"] = generate.percentiles([row["seconds"] for row in predictions])
        summary["forced_retry_rate"] = sum(bool(row["forced_retries"]) for row in predictions) / count
        summary["revision"] = revision_summary(predictions)
    return summary


def revision_summary(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """How the stated prior and the final answer score on the rows that give both, and how far the evidence moved
    the forecast: the Brier gain from prior to answer isolates the retrieval-driven revision."""
    paired = [row for row in predictions if row["prior"] is not None and row["probability"] is not None]
    if not paired:
        return {"paired": 0}
    labels = [row["label"] for row in paired]
    finals = [row["probability"] for row in paired]
    priors = [row["prior"] for row in paired]
    return {
        "paired": len(paired),
        "prior_rate": len(paired) / len(predictions),
        "prior_brier": scoring.brier(priors, labels),
        "final_brier": scoring.brier(finals, labels),
        "mean_abs_revision": sum(abs(f - p) for f, p in zip(finals, priors, strict=True)) / len(paired),
        "toward_outcome_rate": sum((f - p) * (2 * y - 1) > 0 for f, p, y in zip(finals, priors, labels, strict=True))
        / len(paired),
        "unrevised_rate": sum(f == p for f, p in zip(finals, priors, strict=True)) / len(paired),
    }


def _sample_hf(
    args: argparse.Namespace,
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    tokenizer: Any,
    adapter: str,
    model_name: str,
) -> dict[str, dict[str, Any]]:
    from forecasting import hf_backend  # noqa: PLC0415  (torch and peft live only in the training images)

    model = hf_backend.load_model(args.model, args.revision, adapter)
    prompt_ids = [generate.prompt_token_ids(tokenizer, messages, args.reasoning_effort) for _, messages in prepared]
    results = {}
    for seed in args.seeds:
        records = hf_backend.sample(
            model,
            tokenizer,
            prompt_ids,
            seed=seed,
            batch_size=args.batch_size,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )
        for (row, _messages), record in zip(prepared, records, strict=True):
            results[f"{model_name}\n{row['id']}\n{seed}"] = record
    return results


def _write_result(
    args: argparse.Namespace,
    prepared: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    results: dict[str, dict[str, Any]],
    *,
    request_model: str,
    adapter: str,
    backend: str,
    seconds: float,
    out: Path,
) -> dict[str, Any]:
    predictions = []
    for seed in args.seeds:
        for row, _messages in prepared:
            record = results[f"{request_model}\n{row['id']}\n{seed}"]
            content = record["content"]
            prediction = {
                "id": row["id"],
                "seed": seed,
                "label": row["label"],
                "probability": scoring.extract_probability(content),
                "content": content,
                "reasoning_content": record["reasoning_content"],
                "finish_reason": record["finish_reason"],
                "prompt_tokens": record["prompt_tokens"],
                "completion_tokens": record["completion_tokens"],
                "reasoning_tokens": record.get("reasoning_tokens"),
                "model": request_model,
            }
            if args.search:
                prediction.update(
                    {
                        "tool_calls": record["tool_calls"],
                        "turns": len(record["turns"]),
                        "turn_prompt_tokens": [turn["prompt_tokens"] for turn in record["turns"]],
                        "forced": record["forced"],
                        "forced_retries": record["forced_retries"],
                        "prior": scoring.extract_prior(content),
                        "seconds": record["seconds"],
                        "messages": record["messages"],
                    }
                )
            predictions.append(prediction)
    metrics = score_predictions(predictions)
    payload = {
        **metrics,
        "usage": usage_summary(predictions),
        "search": args.search,
        "model": args.model,
        "revision": "" if backend == "openrouter" else args.revision,
        "adapter": adapter,
        "backend": backend,
        "data": args.data,
        "split": args.split,
        "seeds": list(args.seeds),
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seconds": round(seconds, 3),
        "predictions": predictions,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    generate.write_jsonl(out / "predictions.jsonl", predictions)
    summary = {key: value for key, value in payload.items() if key != "predictions"}
    sys.stdout.write(json.dumps(summary) + "\n")
    return payload


def parse_candidates(pairs: list[str], base_model: str) -> dict[str, tuple[str, str]]:
    """Each ``NAME=PATH`` pair's request model and adapter; an empty ``PATH`` is the base model, at most once."""
    candidates: dict[str, tuple[str, str]] = {}
    for pair in pairs:
        name, separator, path = pair.partition("=")
        if not separator or not name or name in candidates or (not path and (base_model, "") in candidates.values()):
            raise SystemExit(f"--candidates takes distinct NAME=PATH pairs and one NAME= base at most, got {pair!r}")
        candidates[name] = (name, generate.resolve_adapter(path)) if path else (base_model, "")
    return candidates


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Sample one completion per item per seed, score, and write the output directory. With ``--candidates`` one
    vLLM server scores every adapter, each into ``out/NAME``, and ``out/selection.json`` lists their metrics."""
    rows = load_forecast_rows(args.data, args.split, args.limit)
    if args.search:
        built = [prompts.build_search_messages(row, search_env.MAX_TOOL_TURNS) for row in rows]
    else:
        built = [prompts.build_messages(row) for row in rows]
    prepared = [
        (row, generate.validate_messages(messages, row["id"])) for row, messages in zip(rows, built, strict=True)
    ]
    backend = resolve_backend(args.backend)
    if args.search and backend == "hf":
        raise SystemExit("--search runs tool episodes on vllm or openrouter, not the hf backend")
    started = time.monotonic()
    if backend == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise SystemExit("--backend openrouter needs OPENROUTER_API_KEY")
        jobs = _jobs(prepared, args.seeds, [args.model], args.search, args.news_db)
        results = _complete(args, OPENROUTER_URL, jobs, api_key)
        return _write_result(
            args,
            prepared,
            results,
            request_model=args.model,
            adapter="",
            backend=backend,
            seconds=time.monotonic() - started,
            out=args.out,
        )
    tokenizer = generate.load_tokenizer(args.model, args.revision, args.template)
    if not args.skip_template_check:
        generate.render_probe(tokenizer)
    if args.candidates:
        candidates = parse_candidates(args.candidates, args.served_model_name)
        loras = {model: path for model, path in candidates.values() if path}
        results = _sample_vllm(args, prepared, tokenizer, loras, [model for model, _ in candidates.values()])
        seconds = time.monotonic() - started
        selection = {}
        for name, (model, path) in candidates.items():
            payload = _write_result(
                args,
                prepared,
                results,
                request_model=model,
                adapter=path,
                backend=backend,
                seconds=seconds,
                out=args.out / name,
            )
            selection[name] = {key: value for key, value in payload.items() if key != "predictions"}
        (args.out / "selection.json").write_text(json.dumps(selection, indent=1) + "\n", encoding="utf-8")
        return selection
    adapter = generate.resolve_adapter(args.adapter) if args.adapter else ""
    request_model = args.lora_name if adapter else args.served_model_name
    if backend == "vllm":
        results = _sample_vllm(args, prepared, tokenizer, {request_model: adapter} if adapter else {}, [request_model])
    else:
        results = _sample_hf(args, prepared, tokenizer, adapter, request_model)
    return _write_result(
        args,
        prepared,
        results,
        request_model=request_model,
        adapter=adapter,
        backend=backend,
        seconds=time.monotonic() - started,
        out=args.out,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The eval command, or ``--compare`` of two metrics files."""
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
    parser.add_argument("--backend", choices=("auto", "vllm", "hf", "openrouter"), default="auto")
    parser.add_argument(
        "--candidates", nargs="+", metavar="NAME=PATH", help="vllm: score several adapters at once; NAME= is the base"
    )
    parser.add_argument("--batch-size", type=int, default=128, help="hf backend: prompts per generate call")
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--revision", default=generate.MODEL_REVISION)
    parser.add_argument("--template", type=Path, default=generate.CHAT_TEMPLATE)
    parser.add_argument("--served-model-name", default=generate.MODEL_ID)
    parser.add_argument("--lora-name", default=generate.LORA_NAME)
    parser.add_argument("--reasoning-effort", default=prompts.REASONING_EFFORT)
    parser.add_argument("--skip-template-check", action="store_true")
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--boot-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--max-seconds", type=float, default=5400)
    parser.add_argument("--n-resamples", type=int)
    parser.add_argument("--search", action="store_true", help="answer with the archive tools over each row's docs")
    parser.add_argument("--news-db", type=Path, help="with --search, also search this CC-NEWS archive")
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = [0, 1, 2]
    if args.control and not args.compare:
        parser.error("--control requires --compare")
    if args.news_db and not args.search:
        parser.error("--news-db requires --search")
    if args.compare and (args.data or args.out):
        parser.error("pass either --compare or --data/--out, not both")
    if args.compare:
        return args
    if not args.data or args.out is None:
        parser.error("--data and --out are required unless --compare is set")
    if any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must be >= 0")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.candidates and (args.adapter or args.backend not in ("auto", "vllm")):
        parser.error("--candidates runs on vllm and replaces --adapter")
    if args.backend == "openrouter" and args.adapter:
        parser.error("--backend openrouter scores a hosted model and takes no --adapter")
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
