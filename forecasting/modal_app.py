"""Modal apps for Muse Glimmer forecasting: ``ftmeta`` prefetches, generates, and evaluates on the vLLM image;
``ftmeta-train`` trains LoRA offline GRPO on one H200 and runs the transformers eval on two (Hopper image);
``ftmeta-train-b200`` trains on one B200. The training images install this checkout editable at ``/workspace``, so
``halo`` is this tree; the vLLM image keeps its own ``PYTHONPATH`` and Halo's patches, and only mounts the checkout.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

from forecasting.train_log import classify_lora_names, lora_tensor_names, parse_train_log, redact

APP_NAME = "ftmeta"
VOLUME_NAME = "ftmeta"
SECRET_NAME = "ftmeta-keys"
VOLUME_MOUNT = "/mnt/ftmeta"
REPO = Path(__file__).resolve().parents[1]
VLLM_REFERENCE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
HOPPER_REFERENCE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
BLACKWELL_REFERENCE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.1"
RECIPE = "examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-lora.yaml"
PERMUTED_RECIPE = "examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-lora-permuted.yaml"
_IGNORED_PARTS = {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache", "wandb"}
_IGNORED_NAMES = {".env"}

app = modal.App(APP_NAME)
train_app = modal.App("ftmeta-train")
b200_app = modal.App("ftmeta-train-b200")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
secret = modal.Secret.from_name(SECRET_NAME)
VOLUMES = {VOLUME_MOUNT: volume}


def _ignore_worktree(path: Path) -> bool:
    if path.name in _IGNORED_NAMES or path.suffix in {".pyc", ".pyo"}:
        return True
    return any(part in _IGNORED_PARTS or part.startswith(".venv") for part in path.parts)


def _image(reference: str, *, install_checkout: bool) -> modal.Image:
    env = {
        "HF_HOME": f"{VOLUME_MOUNT}/hf",
        "HF_HUB_CACHE": f"{VOLUME_MOUNT}/hf/hub",
        "HUGGINGFACE_HUB_CACHE": f"{VOLUME_MOUNT}/hf/hub",
        "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf/datasets",
        "TMPDIR": f"{VOLUME_MOUNT}/tmp",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if install_checkout:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["HALO_DATA_ROOT"] = VOLUME_MOUNT
    else:
        env["VLLM_SERVER_DEV_MODE"] = "0"
    image = (
        modal.Image.from_registry(reference)
        .entrypoint([])
        .env(env)
        .add_local_dir(str(REPO), remote_path="/workspace", copy=install_checkout, ignore=_ignore_worktree)
    )
    if install_checkout:
        return image.run_commands(
            "python3 -m pip install --no-cache-dir 'hatchling>=1.27.0' 'editables>=0.3'",
            "python3 -m pip install --no-deps --no-build-isolation -e /workspace",
        )
    # This entry module imports the package; /workspace stays off the image's PYTHONPATH, which carries vLLM patches.
    return image.add_local_python_source("forecasting")


vllm_image = _image(VLLM_REFERENCE, install_checkout=False)
hopper_image = _image(HOPPER_REFERENCE, install_checkout=True)
blackwell_image = _image(BLACKWELL_REFERENCE, install_checkout=True)


def _prepare() -> None:
    volume.reload()
    root = Path(VOLUME_MOUNT)
    for name in ("hf", "hf/hub", "hf/datasets", "tmp", "data", "rollouts", "checkpoints", "eval", "logs", "cache"):
        (root / name).mkdir(parents=True, exist_ok=True)


def _run(argv: list[str]) -> None:
    completed = subprocess.run(argv, cwd="/workspace", check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(argv)}")


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _sample_memory(stop: threading.Event, samples: list[int]) -> None:
    while not stop.wait(2):
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            continue
        for line in completed.stdout.splitlines():
            text = line.strip()
            if text.isdigit():
                samples.append(int(text))


def _assert_checkout() -> str:
    code = "import inspect\nimport halo\nprint(inspect.getfile(halo))\n"
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd="/workspace", capture_output=True, text=True, check=False
    )
    location = completed.stdout.strip()
    if completed.returncode != 0 or not location.startswith("/workspace/halo/"):
        detail = (completed.stderr or location)[-2000:]
        raise RuntimeError(f"halo is not this checkout ({location or 'no path'}): {detail}")
    return location


def _latest_checkpoint(output_dir: Path) -> Path | None:
    found = [path for path in output_dir.glob("checkpoint-*") if path.is_dir()]
    if not found:
        return None

    def step(path: Path) -> int:
        suffix = path.name.removeprefix("checkpoint-")
        return int(suffix) if suffix.isdigit() else -1

    return max(found, key=step)


def run_training(
    *,
    recipe: str,
    dataset: str,
    output_dir: str,
    max_steps: int,
    save_steps: int,
    max_prompt_length: int,
    max_completion_length: int,
    warmup_steps: int,
    num_train_epochs: float,
    overrides: str,
) -> dict:
    """Launch one-GPU offline GRPO. ``overrides`` is ``key=value`` pairs joined by commas, applied last.
    Checkpoints and the log stay on the volume."""
    _prepare()
    halo_file = _assert_checkout()
    source = Path("/workspace") / recipe
    if not source.is_file():
        raise FileNotFoundError(source)
    # Containers share pids; the run directory name keeps concurrent overlays apart.
    dest = Path(VOLUME_MOUNT) / "tmp" / f"recipe-{Path(output_dir).name}.yaml"
    updates: dict[str, object] = {"output_dir": output_dir}
    if dataset:
        updates["dataset"] = dataset
    if max_steps > 0:
        updates["max_steps"] = max_steps
    if save_steps > 0:
        updates["save_steps"] = save_steps
    if max_prompt_length > 0:
        updates["max_prompt_length"] = max_prompt_length
    if max_completion_length > 0:
        updates["max_completion_length"] = max_completion_length
    if warmup_steps >= 0:
        updates["warmup_steps"] = warmup_steps
    if num_train_epochs > 0:
        updates["num_train_epochs"] = num_train_epochs
    argv = [
        sys.executable,
        "-m",
        "forecasting.generate",
        "--overlay-recipe",
        str(source),
        "--overlay-out",
        str(dest),
    ]
    for key, value in updates.items():
        argv.extend(["--set", f"{key}={value}"])
    for pair in filter(None, (part.strip() for part in overrides.split(","))):
        argv.extend(["--set", pair])
    _run(argv)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    samples: list[int] = []
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_memory, args=(stop, samples), daemon=True)
    sampler.start()
    started = time.monotonic()
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    completed = subprocess.run(
        ["halo", "launch", "grpo/offline", str(dest), "-n", "1"],
        cwd="/workspace",
        env=env,
        check=False,
    )
    elapsed = time.monotonic() - started
    stop.set()
    sampler.join(timeout=5)
    log_path = Path(output_dir) / "log" / "run.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    parsed = parse_train_log(log_text)
    checkpoint = _latest_checkpoint(Path(output_dir))
    lora = None
    if checkpoint is not None:
        lora = classify_lora_names(lora_tensor_names(checkpoint))
        lora["checkpoint"] = str(checkpoint)
    result = {
        "returncode": completed.returncode,
        "halo_file": halo_file,
        "recipe": str(dest),
        "output_dir": output_dir,
        "seconds": round(elapsed, 3),
        "peak_memory_mib": max(samples) if samples else None,
        "log": parsed,
        "lora": lora,
    }
    record = Path(output_dir) / "train-result.json"
    record.write_text(json.dumps(result) + "\n", encoding="utf-8")
    volume.commit()
    if completed.returncode != 0:
        tail = redact("\n".join(log_text.splitlines()[-40:]))
        raise RuntimeError(f"halo launch exited {completed.returncode}\n{tail}")
    if lora is None and save_steps > 0:
        raise RuntimeError(f"training finished but {output_dir} has no checkpoint")
    if lora is not None and (lora["pairs"] != 364 or lora["layers"] != 52 or lora["n_projections"] != 7):
        raise RuntimeError(f"LoRA targets are not 52 layers x 7 projections: {lora}")
    return result


@app.function(
    image=vllm_image,
    cpu=2,
    memory=8192,
    timeout=10800,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def prefetch() -> dict:
    """Download the checkpoint onto the volume and record which eval libraries the image has."""
    _prepare()
    logs = Path(VOLUME_MOUNT) / "logs"
    _run([sys.executable, "-m", "forecasting.general_check", "--probe-only", "--out", str(logs)])
    volume.commit()
    stats = logs / "prefetch.json"
    _run(
        [
            sys.executable,
            "-m",
            "forecasting.generate",
            "--prefetch-only",
            "--stats",
            str(stats),
        ]
    )
    volume.commit()
    payload = _read_json(stats)
    imports_file = logs / "imports.json"
    if imports_file.exists():
        payload["imports"] = json.loads(imports_file.read_text(encoding="utf-8"))
    return payload


@app.function(
    image=vllm_image,
    cpu=2,
    memory=8192,
    timeout=1800,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def probe() -> dict:
    """Import-check lm_eval, IFEval, and the libraries the eval scripts use. No GPU."""
    _prepare()
    out = Path(VOLUME_MOUNT) / "logs"
    _run([sys.executable, "-m", "forecasting.general_check", "--probe-only", "--out", str(out)])
    volume.commit()
    path = out / "imports.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
    raise FileNotFoundError(path)


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=7200,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def generate(
    data_path: str,
    out_path: str,
    train_out_path: str = "",
    stats_path: str = "",
    split: str = "dev",
    limit: int = 0,
    completions: int = 8,
    max_tokens: int = 8192,
    max_generation_seconds: int = 2400,
    adapter: str = "",
    resume: bool = True,
) -> dict:
    """Sample G completions per item on one H200 and write the rollout schema."""
    _prepare()
    stats = stats_path or str(Path(out_path).with_suffix(".stats.json"))
    argv = [
        sys.executable,
        "-m",
        "forecasting.generate",
        "--data",
        data_path,
        "--out",
        out_path,
        "--stats",
        stats,
        "--split",
        split,
        "--limit",
        str(limit),
        "--completions",
        str(completions),
        "--max-tokens",
        str(max_tokens),
        "--max-generation-seconds",
        str(max_generation_seconds),
    ]
    if train_out_path:
        argv.extend(["--train-out", train_out_path])
    if adapter:
        argv.extend(["--adapter", adapter])
    if not resume:
        argv.append("--no-resume")
    try:
        _run(argv)
    finally:
        volume.commit()
    return _read_json(Path(stats))


def _evaluate(
    backend: str,
    *,
    data_path: str,
    out_path: str,
    seeds: str,
    split: str,
    adapter: str,
    limit: int,
    max_tokens: int,
    batch_size: int = 0,
    search: bool = False,
    news_db: str = "",
) -> dict:
    _prepare()
    argv = [
        sys.executable,
        "-m",
        "forecasting.eval",
        "--backend",
        backend,
        "--data",
        data_path,
        "--split",
        split,
        "--seeds",
        *[part.strip() for part in seeds.split(",") if part.strip()],
        "--out",
        out_path,
        "--limit",
        str(limit),
    ]
    if adapter:
        argv.extend(["--adapter", adapter])
    if max_tokens > 0:
        argv.extend(["--max-tokens", str(max_tokens)])
    if batch_size > 0:
        argv.extend(["--batch-size", str(batch_size)])
    if search:
        argv.append("--search")
    if news_db:
        argv.extend(["--news-db", news_db])
    try:
        _run(argv)
    finally:
        volume.commit()
    metrics = _read_json(Path(out_path) / "metrics.json")
    return {key: value for key, value in metrics.items() if key != "predictions"}


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=7200,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def evaluate(
    data_path: str,
    out_path: str,
    seeds: str = "0,1,2",
    split: str = "test",
    adapter: str = "",
    limit: int = 0,
    max_tokens: int = 0,
    search: bool = False,
    news_db: str = "",
) -> dict:
    """``python -m forecasting.eval`` on vLLM and one H200. ``out_path`` is on the volume, outside the repo. ``search``
    answers with the archive tools over each row's ``docs`` and, given ``news_db``, the shared news archive."""
    return _evaluate(
        "vllm",
        data_path=data_path,
        out_path=out_path,
        seeds=seeds,
        split=split,
        adapter=adapter,
        limit=limit,
        max_tokens=max_tokens,
        search=search,
        news_db=news_db,
    )


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=7200,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def rollouts(
    data_path: str,
    out_path: str,
    train_out_path: str,
    permuted_out_path: str,
    split: str = "train",
    limit: int = 0,
    completions: int = 8,
    max_tokens: int = 2048,
    max_generation_seconds: int = 3000,
    decision_share: float = 0.7,
    max_prompt_tokens: int = 0,
    adapter: str = "",
    news_db: str = "",
) -> dict:
    """Multi-turn archive-tool rollouts and their main and permuted training rows (``forecasting.agent``), one H200."""
    _prepare()
    stats = str(Path(out_path).with_suffix(".stats.json"))
    argv = [sys.executable, "-m", "forecasting.agent", "--data", data_path, "--split", split, "--limit", str(limit)]
    argv += ["--out", out_path, "--train-out", train_out_path, "--permuted-out", permuted_out_path, "--stats", stats]
    argv += ["--completions", str(completions), "--max-tokens", str(max_tokens)]
    argv += ["--max-generation-seconds", str(max_generation_seconds), "--decision-share", str(decision_share)]
    argv += ["--max-prompt-tokens", str(max_prompt_tokens)]
    if adapter:
        argv.extend(["--adapter", adapter])
    if news_db:
        argv.extend(["--news-db", news_db])
    try:
        _run(argv)
    finally:
        volume.commit()
    return _read_json(Path(stats))


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=5400,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def answer_rollouts(
    items_path: str,
    news_db: str,
    out_path: str,
    limit: int = 0,
    completions: int = 8,
    max_tokens: int = 2048,
    max_generation_seconds: int = 3000,
) -> dict:
    """G episodes per tool-history item (``forecasting.answer_sampling``), one H200."""
    _prepare()
    argv = [sys.executable, "-m", "forecasting.answer_sampling", "--items", items_path, "--news-db", news_db]
    argv += ["--out", out_path, "--limit", str(limit), "--completions", str(completions)]
    argv += ["--max-tokens", str(max_tokens), "--max-generation-seconds", str(max_generation_seconds)]
    try:
        _run(argv)
    finally:
        volume.commit()
    return {"out": out_path, "bytes": Path(out_path).stat().st_size}


@train_app.function(
    image=hopper_image,
    gpu="H200",
    timeout=7200,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def evaluate_hf(
    data_path: str,
    out_path: str,
    seeds: str = "0,1,2",
    split: str = "test",
    adapter: str = "",
    limit: int = 0,
    max_tokens: int = 0,
    batch_size: int = 0,
) -> dict:
    """The same eval on transformers (``--backend hf``) and one H200 of the Hopper image, which has no vLLM."""
    return _evaluate(
        "hf",
        data_path=data_path,
        out_path=out_path,
        seeds=seeds,
        split=split,
        adapter=adapter,
        limit=limit,
        max_tokens=max_tokens,
        batch_size=batch_size,
    )


@train_app.function(image=hopper_image, cpu=4, memory=16384, timeout=1800, volumes=VOLUMES, retries=0)
def export_ema(run_dir: str, steps: str) -> list[str]:
    """``checkpoint-N/ema-adapter`` of each listed step of ``run_dir``."""
    from forecasting.ema_adapter import export_ema_adapter  # noqa: PLC0415  (halo lives only in the training images)

    _prepare()
    try:
        return [str(export_ema_adapter(Path(run_dir) / f"checkpoint-{step.strip()}")) for step in steps.split(",")]
    finally:
        volume.commit()


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=7200,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def evaluate_candidates(
    candidates: str,
    out_path: str,
    data_path: str,
    split: str = "dev",
    seeds: str = "0",
    search: bool = False,
    news_db: str = "",
    concurrency: int = 0,
) -> dict:
    """Comma-separated ``NAME=PATH`` adapters (an empty ``PATH`` is the base model) scored on ``split`` from one vLLM
    server, each into ``out_path/NAME``; returns their ``selection.json``. A positive ``concurrency`` sets both the
    episode workers and vLLM's ``max_num_seqs``."""
    _prepare()
    argv = [sys.executable, "-m", "forecasting.eval", "--backend", "vllm", "--data", data_path, "--split", split]
    argv += ["--seeds", *seeds.split(","), "--out", out_path, "--candidates", *candidates.split(",")]
    if search:
        argv.append("--search")
    if news_db:
        argv.extend(["--news-db", news_db])
    if concurrency:
        argv.extend(["--workers", str(concurrency), "--max-num-seqs", str(concurrency)])
    try:
        _run(argv)
    finally:
        volume.commit()
    return _read_json(Path(out_path) / "selection.json")


@app.function(
    image=vllm_image,
    gpu="H200",
    timeout=7200,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def general_check(
    out_path: str,
    adapter: str = "",
    mmlu: int = 300,
    gsm8k: int = 300,
    instructions: int = 150,
    concurrency: int = 0,
) -> dict:
    """Score the fixed MMLU, GSM8K, and instruction subsets on one H200. A positive ``concurrency`` sets both the
    request workers and vLLM's ``max_num_seqs``."""
    _prepare()
    argv = [
        sys.executable,
        "-m",
        "forecasting.general_check",
        "--out",
        out_path,
        "--mmlu",
        str(mmlu),
        "--gsm8k",
        str(gsm8k),
        "--instructions",
        str(instructions),
    ]
    if adapter:
        argv.extend(["--adapter", adapter])
    if concurrency:
        argv.extend(["--workers", str(concurrency), "--max-num-seqs", str(concurrency)])
    try:
        _run(argv)
    finally:
        volume.commit()
    payload = _read_json(Path(out_path) / "metrics.json")
    return {key: value for key, value in payload.items() if key != "items"}


@train_app.function(
    image=hopper_image,
    gpu="H200",
    timeout=86400,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def train(
    dataset: str = "",
    output_dir: str = "/mnt/ftmeta/checkpoints/forecasting-lora",
    recipe: str = RECIPE,
    max_steps: int = 0,
    save_steps: int = 0,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
    warmup_steps: int = -1,
    num_train_epochs: float = 0,
    overrides: str = "",
) -> dict:
    """One H200. ``halo launch grpo/offline <recipe> -n 1`` with the output directory on the volume."""
    return run_training(
        recipe=recipe,
        dataset=dataset,
        output_dir=output_dir,
        max_steps=max_steps,
        save_steps=save_steps,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        warmup_steps=warmup_steps,
        num_train_epochs=num_train_epochs,
        overrides=overrides,
    )


@b200_app.function(
    image=blackwell_image,
    gpu="B200",
    timeout=86400,
    volumes=VOLUMES,
    secrets=[secret],
    retries=0,
    max_containers=1,
    scaledown_window=5,
)
def train_b200(
    dataset: str = "",
    output_dir: str = "/mnt/ftmeta/checkpoints/forecasting-lora",
    recipe: str = RECIPE,
    max_steps: int = 0,
    save_steps: int = 0,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
    warmup_steps: int = -1,
    num_train_epochs: float = 0,
    overrides: str = "",
) -> dict:
    """One B200 on the Blackwell image. Same recipe and volume layout as ``train``."""
    return run_training(
        recipe=recipe,
        dataset=dataset,
        output_dir=output_dir,
        max_steps=max_steps,
        save_steps=save_steps,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        warmup_steps=warmup_steps,
        num_train_epochs=num_train_epochs,
        overrides=overrides,
    )


@train_app.local_entrypoint()
def smoke(
    dataset: str,
    output_dir: str = "/mnt/ftmeta/checkpoints/pilot-smoke",
    max_steps: int = 8,
    max_prompt_length: int = 0,
    max_completion_length: int = 0,
) -> None:
    """A few optimizer steps, capped at 90 minutes so a hang cannot spend the pilot budget."""
    result = train.with_options(timeout=5400).remote(
        dataset=dataset,
        output_dir=output_dir,
        max_steps=max_steps,
        save_steps=max_steps,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        warmup_steps=0,
        num_train_epochs=3.0,
    )
    sys.stdout.write(json.dumps(result) + "\n")
