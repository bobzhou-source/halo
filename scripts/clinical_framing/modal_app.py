"""Modal launcher for the clinical-framing runs of Nemotron 3.5 Lightning: model download and data upload, EP=2 LoRA
SFT and offline GRPO on 2x H200 (Halo's Hopper image), and vLLM on 1x H200 for the letter readout and the thinking-on
evaluation, rollouts and probe. One local entrypoint per step:
`modal run scripts/clinical_framing/modal_app.py::<step> --help`.
"""

import contextlib
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import modal

MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
# The immutable -<Halo version> pins of the Makefile's VERSION; the moving tags would change under a rerun.
HALO_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
SFT_RECIPE = "examples/sft/nemotron_h/nemotron-3.5-lightning-clinical-canonical-ep2-lora.yaml"
GRPO_RECIPES = {
    "letter": "examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-clinical-ep2-lora.yaml",
    "reasoning": "examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-lightning-clinical-reasoning-ep2-lora.yaml",
}

# Cost assumption: an H200 bills $4.99/GPU-h (CPU $0.0473/core-h and memory $0.008/GiB-h on top), so each timeout
# caps its step at timeout x GPUs x $4.99: SFT $10, GRPO $15, an evaluation $3.7, rollouts $3.3, a thinking-on
# evaluation or rollout set $5.
GPU_HOUR_USD = 4.99
TRAIN_GPUS = 2
DOWNLOAD_TIMEOUT_S = 2 * 3600
SFT_TIMEOUT_S = 60 * 60
GRPO_TIMEOUT_S = 90 * 60
EVAL_TIMEOUT_S = 45 * 60
ROLLOUTS_TIMEOUT_S = 40 * 60
THINKING_TIMEOUT_S = 60 * 60

REMOTE_REPO = Path("/workspace")
HF_MOUNT = Path("/hf")
RUNS_MOUNT = Path("/runs")
WORK_DIR = RUNS_MOUNT / "ft-nemotron"
DATA_DIR = WORK_DIR / "data"
BASE_SNAPSHOT = HF_MOUNT / "hub" / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / MODEL_REVISION
BASE_TOKENIZER_FILES = ("chat_template.jinja", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json")

# Inside a container this module sits under /root, and the repo is the image's /workspace.
REPO_DIR = Path(__file__).resolve().parents[2] if modal.is_local() else REMOTE_REPO
# The image build's own ignore list: no .git, .env, caches, weights or data directories.
REPO_IGNORE = modal.FilePatternMatcher.from_file(REPO_DIR / ".dockerignore")

HF_CACHE = modal.Volume.from_name("ft-nemotron-hf-cache")
RUNS = modal.Volume.from_name("halo-runs")
HF_SECRET = modal.Secret.from_name("ft-nemotron-hf")

# The checkout replaces the image's /workspace, where Halo is installed editable, so the run trains this tree.
halo_image = (
    modal.Image.from_registry(HALO_IMAGE_TAG)
    .entrypoint([])
    .env({"HF_HOME": str(HF_MOUNT), "HF_DATASETS_CACHE": "/tmp/hf-datasets"})
    .add_local_dir(REPO_DIR, str(REMOTE_REPO), ignore=REPO_IGNORE)
)
# The vLLM image ships python3 alone, and Modal's base setup runs on the image's `python`. The evaluation itself
# installs nothing, as on a judge's node.
vllm_image = (
    modal.Image.from_registry(
        VLLM_IMAGE_TAG, setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python']
    )
    .entrypoint([])
    .env({"HF_HOME": str(HF_MOUNT)})
    .add_local_dir(REPO_DIR, str(REMOTE_REPO), ignore=REPO_IGNORE)
)

with halo_image.imports():
    import yaml
    from huggingface_hub import HfApi, snapshot_download

app = modal.App("ft-nemotron-clinical")
volumes = {HF_MOUNT: HF_CACHE, RUNS_MOUNT: RUNS}


@contextlib.contextmanager
def wall_clock(step: str, gpus: int) -> Iterator[None]:
    """Print the step's wall time, and its GPU cost at :data:`GPU_HOUR_USD` on a GPU step, whether it finishes or
    raises."""
    started = time.monotonic()
    try:
        yield
    finally:
        hours = (time.monotonic() - started) / 3600
        cost = f" on {gpus}x H200 = ${hours * gpus * GPU_HOUR_USD:.2f} of GPU time" if gpus else " (CPU only)"
        print(f"[{step}] wall {hours * 60:.1f} min{cost}", flush=True)


def resolve_final_checkpoint(run: str) -> Path:
    """The last complete ``checkpoint-<step>`` of ``run`` (``trainer_state.json`` is written last)."""
    run_dir = WORK_DIR / "runs" / run
    complete = [path for path in run_dir.glob("checkpoint-*") if (path / "trainer_state.json").is_file()]
    if not complete:
        raise FileNotFoundError(
            f"{run_dir} holds no complete checkpoint; train it with train_sft or train_grpo first."
        )
    return max(complete, key=lambda path: int(path.name.removeprefix("checkpoint-")))


def resolve_model_path(model: str) -> Path:
    """``base`` -> the pinned hub snapshot in the cache volume; ``<run>/checkpoint-<step>`` -> that checkpoint;
    anything else -> that run's final checkpoint."""
    if "/" in model:
        return require_file(WORK_DIR / "runs" / model / "trainer_state.json", "that checkpoint is incomplete").parent
    if model != "base":
        return resolve_final_checkpoint(model)
    if not (BASE_SNAPSHOT / "config.json").is_file():
        raise FileNotFoundError(f"{BASE_SNAPSHOT} is missing; run download_model first.")
    return BASE_SNAPSHOT


def require_file(path: Path, remedy: str) -> Path:
    """``path`` when it is a file, else a ``FileNotFoundError`` naming ``remedy``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; {remedy}.")
    return path


def run_command(command: list[str]) -> None:
    """Run ``command`` from the checkout, committing the runs volume whether it succeeds or raises."""
    print(shlex.join(command), flush=True)
    try:
        subprocess.run(command, cwd=REMOTE_REPO, check=True)
    finally:
        RUNS.commit()


def train(recipe: str, script: str, run: str, dataset: Path, model: str, overrides: str) -> str:
    """Launch ``script`` under torchrun on a copy of ``recipe`` that reads ``dataset``, starts from ``model`` and
    writes the run's directory; returns its final checkpoint."""
    config = yaml.safe_load((REMOTE_REPO / recipe).read_text())
    config["dataset"] = [str(dataset)]
    config["output_dir"] = str(WORK_DIR / "runs" / run)
    if model != "base":
        # A checkpoint directory has no hub revision; the recipe's pin names the base's.
        config["model_name_or_path"] = str(resolve_final_checkpoint(model))
        del config["model_revision"]
    config_path = WORK_DIR / "configs" / f"{run}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    run_command(["torchrun", f"--nproc_per_node={TRAIN_GPUS}", script, str(config_path), *shlex.split(overrides)])
    checkpoint = resolve_final_checkpoint(run)
    restore_base_tokenizer(checkpoint)
    return str(checkpoint)


def restore_base_tokenizer(checkpoint: Path) -> None:
    """Put the base release's tokenizer files back into ``checkpoint``: the GRPO recipe trains under a letter-answer
    template and both recipes override the pad token, while the served checkpoint keeps the release's chat template."""
    for name in BASE_TOKENIZER_FILES:
        shutil.copyfile(require_file(BASE_SNAPSHOT / name, "run download_model first"), checkpoint / name)
    RUNS.commit()


@app.function(image=halo_image, volumes=volumes, secrets=[HF_SECRET], cpu=4, memory=16384, timeout=DOWNLOAD_TIMEOUT_S)
def fetch_model() -> str:
    with wall_clock("download_model", 0):
        path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
        HF_CACHE.commit()
    return path


@app.function(
    image=halo_image,
    volumes=volumes,
    gpu=f"H200:{TRAIN_GPUS}",
    cpu=8,
    memory=65536,
    timeout=SFT_TIMEOUT_S,
    env={"HF_HUB_OFFLINE": "1"},
)
def run_sft(run: str, dataset: str, model: str, overrides: str) -> str:
    data = require_file(DATA_DIR / dataset, "upload it with upload_data")
    with wall_clock(f"train_sft {run}", TRAIN_GPUS):
        return train(SFT_RECIPE, "scripts/training/sft.py", run, data, model, overrides)


@app.function(
    image=halo_image,
    volumes=volumes,
    gpu=f"H200:{TRAIN_GPUS}",
    cpu=8,
    memory=65536,
    timeout=GRPO_TIMEOUT_S,
    env={"HF_HUB_OFFLINE": "1"},
)
def run_grpo(run: str, groups: str, model: str, overrides: str, recipe: str) -> str:
    data = require_file(WORK_DIR / "rollouts" / f"{groups}.jsonl", "write it with a rollouts step")
    with wall_clock(f"train_grpo {run}", TRAIN_GPUS):
        return train(GRPO_RECIPES[recipe], "scripts/training/grpo/offline.py", run, data, model, overrides)


@app.function(image=vllm_image, volumes=volumes, gpu="H200", cpu=4, memory=32768, timeout=EVAL_TIMEOUT_S)
def run_evaluation(model: str, name: str, mmlu_limit: int) -> str:
    out = WORK_DIR / "eval" / name
    command = [sys.executable, "-m", "scripts.clinical_framing.evaluate", "--data", str(DATA_DIR)]
    command += ["--model", str(resolve_model_path(model)), "--out", str(out)]
    if mmlu_limit >= 0:
        command += ["--mmlu-limit", str(mmlu_limit)]
    with wall_clock(f"evaluate {name}", 1):
        run_command(command)
    return (out / "metrics.json").read_text()


@app.function(image=vllm_image, volumes=volumes, gpu="H200", cpu=4, memory=32768, timeout=ROLLOUTS_TIMEOUT_S)
def run_rollouts(model: str, name: str, max_groups: int, seed: int) -> str:
    out = WORK_DIR / "rollouts" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.clinical_framing.rollouts", "--data", str(DATA_DIR)]
    command += ["--model", str(resolve_model_path(model)), "--out", str(out)]
    command += ["--max-groups", str(max_groups), "--seed", str(seed)]
    with wall_clock(f"rollouts {name}", 1):
        run_command(command)
    return str(out)


@app.function(image=vllm_image, volumes=volumes, gpu="H200", cpu=4, memory=32768, timeout=THINKING_TIMEOUT_S)
def run_thinking(module: str, model: str, out: str, args: str) -> str:
    """``scripts.clinical_framing.<module>`` (reasoning_eval or reasoning_rollouts) on ``model`` with the uploaded data,
    writing ``out`` under the runs volume."""
    target = WORK_DIR / out
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", f"scripts.clinical_framing.{module}", "--data", str(DATA_DIR)]
    command += ["--model", str(resolve_model_path(model)), "--out", str(target), *shlex.split(args)]
    with wall_clock(f"{module} {out}", 1):
        run_command(command)
    return str(target)


@app.function(image=halo_image, volumes=volumes, secrets=[HF_SECRET], cpu=8, memory=16384, timeout=DOWNLOAD_TIMEOUT_S)
def push_checkpoint(run: str, repo: str, card: str) -> str:
    """Upload ``run``'s final checkpoint (weights, config, the release's tokenizer) to the private model ``repo``,
    with ``card`` as its README."""
    checkpoint = resolve_final_checkpoint(run)
    api = HfApi()
    with wall_clock(f"publish {run}", 0):
        api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            repo_id=repo,
            repo_type="model",
            folder_path=checkpoint,
            ignore_patterns=["rng_state*", "training_args.bin", "optimizer*", "scheduler*", "README.md"],
        )
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="model")
    return api.repo_info(repo, repo_type="model").sha


@app.local_entrypoint()
def download_model():
    """Fetch the pinned release into the ft-nemotron-hf-cache volume (CPU only)."""
    print(fetch_model.remote())


@app.local_entrypoint()
def upload_data(data: str):
    """Copy the built data directory (scripts.clinical_framing.build's --out) to halo-runs:/ft-nemotron/data."""
    source = Path(data).expanduser().resolve()
    require_file(source / "sft_canonical.jsonl", "pass the directory scripts.clinical_framing.build wrote")
    with RUNS.batch_upload(force=True) as batch:
        batch.put_directory(str(source), f"/{DATA_DIR.relative_to(RUNS_MOUNT)}")
    print(f"{source} -> halo-runs:/{DATA_DIR.relative_to(RUNS_MOUNT)}")


@app.local_entrypoint()
def evaluate(model: str = "base", name: str = "", mmlu_limit: int = -1):
    """Score ``model`` (``base`` or a run name) on the uploaded eval sets; ``mmlu_limit`` -1 scores all of MMLU, 0
    skips it."""
    print(run_evaluation.remote(model, name or model, mmlu_limit))


@app.local_entrypoint()
def rollouts(model: str = "base", name: str = "", max_groups: int = 3200, seed: int = 0):
    """Offline GRPO groups from the policy ``model``'s letter readout of grpo_pool.jsonl. 3,200 groups (~8.9k rows
    of two or three options) is ~140 steps of the GRPO recipe."""
    print(run_rollouts.remote(model, name or f"{model}-s{seed}", max_groups, seed))


@app.local_entrypoint()
def reasoning_eval(model: str = "base", name: str = "", args: str = ""):
    """Thinking-on evaluation of ``model`` (``base``, a run, or ``<run>/checkpoint-<step>``) into
    halo-runs:/ft-nemotron/reasoning-eval/<name>; ``args`` passes reasoning_eval flags."""
    print(run_thinking.remote("reasoning_eval", model, f"reasoning-eval/{name or model}", args))


@app.local_entrypoint()
def reasoning_rollouts(model: str = "base", name: str = "", args: str = ""):
    """Thinking-on offline GRPO groups sampled from ``model`` into halo-runs:/ft-nemotron/rollouts/<name>.jsonl;
    ``args`` passes reasoning_rollouts flags."""
    print(run_thinking.remote("reasoning_rollouts", model, f"rollouts/{name or model + '-reasoning'}.jsonl", args))


@app.local_entrypoint()
def train_sft(run: str, dataset: str = "sft_canonical.jsonl", model: str = "base", overrides: str = ""):
    """LoRA SFT of ``model`` on one uploaded data file; ``overrides`` takes scalar flags, as
    ``--overrides='--num_train_epochs=1 --weight_ema_decay=0.99'``."""
    print(run_sft.remote(run, dataset, model, overrides))


@app.local_entrypoint()
def train_grpo(run: str, groups: str, model: str = "base", overrides: str = "", recipe: str = "letter"):
    """Offline GRPO of ``model`` (``base`` or an SFT run, which is then also the KL reference) on a rollouts step's
    ``groups`` file, under the ``letter`` or the thinking-on ``reasoning`` recipe."""
    if recipe not in GRPO_RECIPES:
        raise ValueError(f"recipe {recipe!r} is not one of {sorted(GRPO_RECIPES)}")
    print(run_grpo.remote(run, groups, model, overrides, recipe))


@app.local_entrypoint()
def publish_model(run: str, repo: str, card: str):
    """Upload ``run``'s final checkpoint to the private Hugging Face model ``repo`` with the local markdown file
    ``card`` as its README."""
    print(push_checkpoint.remote(run, repo, Path(card).expanduser().read_text()))
