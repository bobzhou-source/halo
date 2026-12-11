"""Sample Muse Glimmer forecasting rollouts and the pieces the eval and train paths share.

Run as ``python forecasting/generate.py`` from a checkout. The repo root is inserted on
``sys.path`` because that invocation puts ``forecasting/`` there instead, which cannot
import this package.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import json
import logging
import math
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
CHAT_TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
LORA_NAME = "forecast"
DEFAULT_MAX_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 1.0
DEFAULT_COMPLETIONS = 8
H200_DOLLARS_PER_HOUR = 4.99
B200_DOLLARS_PER_HOUR = 7.49
_SEED_MODULUS = 0x7FFFFFFF
_ROLLOUT_KEYS = (
    "id",
    "label",
    "prompt",
    "reasoning_effort",
    "completions",
    "finish_reasons",
    "completion_tokens",
)
_LORA_PAIR = re.compile(
    r"language_model\.layers\.(\d+)\."
    r"(self_attn(?:\.original_attention)?\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    r"\.lora_A\b"
)
_NUMBER = r"['\"]?([+-]?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?)"
_LOSS_LINE = re.compile(rf"""['"]loss['"]\s*:\s*{_NUMBER}""")
_TRAIN_RUNTIME = re.compile(rf"""['"]train_runtime['"]\s*:\s*{_NUMBER}""")
_TRAIN_STEPS = re.compile(rf"""['"]train_steps_per_second['"]\s*:\s*{_NUMBER}""")
_TRAINABLE = re.compile(r"trainable param(?:eter)?s\s*[:=]\s*([\d,]+)", re.IGNORECASE)
_TQDM_ELAPSED = re.compile(r"(\d+)/(\d+)\s+\[(\d+:\d+(?::\d+)?)<")
_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:,(\d+))?")
_PLAIN_YAML = re.compile(r"^[A-Za-z0-9_./+-]+$")
_YAML_RESERVED = {"yes", "no", "true", "false", "null", "none", "on", "off"}
_SECRET = re.compile(
    r"hf_[A-Za-z0-9]+|sk-[A-Za-z0-9]+|Bearer [A-Za-z0-9._\-]+|(?i:api[_-]?key[\"']?\s*[:=]\s*[\"']?[^\s\"']+)"
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_root() -> Path:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


_ROOT = _ensure_root()


@functools.cache
def _scoring() -> Any:
    return importlib.import_module("forecasting.scoring")


def sample_seed(item_id: str, sample_index: int, run_seed: int = 0) -> int:
    """Stable vLLM seed for one item and sample. Changing either input changes the seed."""
    if sample_index < 0:
        raise ValueError(f"sample_index must be >= 0, got {sample_index}")
    digest = hashlib.sha256(f"{run_seed}\n{item_id}\n{sample_index}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & _SEED_MODULUS


def request_seed(item_id: str, sample_index: int, run_seed: int, *, per_sample: bool) -> int:
    """Per-sample hash, or the run seed itself when every item in a pass shares one seed."""
    if not per_sample:
        if run_seed < 0 or run_seed > _SEED_MODULUS:
            raise ValueError(f"seed {run_seed} is outside vLLM's signed 32-bit range")
        return run_seed
    return sample_seed(item_id, sample_index, run_seed)


def percentiles(values: list[float]) -> dict[str, float]:
    """Linear p50, p95, min, and max. One value is every percentile."""
    if not values:
        raise ValueError("no values to summarize")
    ordered = sorted(float(value) for value in values)

    def pick(quantile: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        position = quantile * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    return {"min": ordered[0], "p50": pick(0.5), "p95": pick(0.95), "max": ordered[-1], "n": float(len(ordered))}


def _round_up(value: float, step: int = 256) -> int:
    return int(math.ceil(value / step) * step)


def choose_lengths(
    prompt_tokens: dict[str, float], completion_tokens: dict[str, float], length_rate: float
) -> dict[str, int]:
    """Caps from a pilot: prompts cover the longest seen; completions cover p95 unless the cap censored them."""
    prompt = _round_up(max(prompt_tokens["max"], prompt_tokens["p95"]))
    if length_rate >= 0.02:
        completion = _round_up(completion_tokens["max"])
    else:
        completion = _round_up(max(completion_tokens["p95"] * 1.25, completion_tokens["p95"] + 256))
    return {"max_prompt_length": max(prompt, 256), "max_completion_length": max(completion, 256)}


def context_length(prompt_tokens: int, max_tokens: int, margin: int = 256, ceiling: int = 65536) -> int:
    """``max_model_len`` for one server. Above the ceiling the run stops instead of truncating silently."""
    length = prompt_tokens + max_tokens + margin
    if length > ceiling:
        raise ValueError(f"max model length {length} exceeds {ceiling}")
    return length


def redact(text: str) -> str:
    """Strip Hub and API tokens from a log tail before it is stored or raised."""

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("hf_"):
            return "hf_[redacted]"
        if token.startswith("sk-"):
            return "sk-[redacted]"
        if token.startswith("Bearer "):
            return "Bearer [redacted]"
        return "[redacted]"

    return _SECRET.sub(replace, text)


def yaml_scalar(value: object) -> str:
    """One YAML value. Numbers stay numbers; strings that YAML would coerce are quoted."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        rendered = format(value, ".12g")
        if "." not in rendered and "e" not in rendered.lower():
            rendered += ".0"
        return rendered
    if not isinstance(value, str):
        raise TypeError(f"cannot write {type(value).__name__} as a YAML scalar")
    if value and _PLAIN_YAML.fullmatch(value) and value.lower() not in _YAML_RESERVED and not value[0].isdigit():
        return value
    return json.dumps(value)


def overlay_yaml_keys(text: str, updates: dict[str, str]) -> str:
    """Replace uncommented top-level keys. Comments stay comments. Missing keys are appended.

    ``updates`` values are already YAML text from :func:`yaml_scalar`.
    """
    lines = text.splitlines(keepends=True)
    seen: set[str] = set()
    out: list[str] = []
    key_at_column_0 = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:")
    for line in lines:
        if line.lstrip().startswith("#"):
            out.append(line)
            continue
        match = key_at_column_0.match(line)
        if match and match.group(1) in updates:
            key = match.group(1)
            seen.add(key)
            newline = "\n" if line.endswith("\n") else ""
            out.append(f"{key}: {updates[key]}{newline}")
            continue
        out.append(line)
    missing = [key for key in updates if key not in seen]
    if missing:
        if out and not out[-1].endswith("\n"):
            out[-1] = out[-1] + "\n"
        for key in missing:
            out.append(f"{key}: {updates[key]}\n")
    return "".join(out)


def build_serve_command(
    *,
    model: str,
    revision: str,
    template: str,
    served_model_name: str,
    port: int,
    max_model_len: int,
    max_num_seqs: int,
    gpu_memory_utilization: float,
    adapter: str = "",
    lora_name: str = LORA_NAME,
) -> list[str]:
    """``vllm serve`` argv. The reasoning parser is what splits ``reasoning_content`` from ``content``."""
    command = [
        "vllm",
        "serve",
        model,
        "--revision",
        revision,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--chat-template",
        template,
        "--reasoning-parser",
        "muse_glimmer",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse_glimmer",
        "--dtype",
        "bfloat16",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--enable-prefix-caching",
        "--max-num-seqs",
        str(max_num_seqs),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--served-model-name",
        served_model_name,
        "--max-model-len",
        str(max_model_len),
    ]
    if adapter:
        command.extend(["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{lora_name}={adapter}"])
    return command


def assert_reasoning_template(rendered: str) -> None:
    """The probe render states the effort, states no date, and stops on the assistant turn."""
    if "Reasoning strength: medium." not in rendered:
        raise RuntimeError("chat template did not render 'Reasoning strength: medium.'")
    if "Current date:" in rendered:
        raise RuntimeError("chat template rendered a current date without current_date being passed")
    if not rendered.rstrip().endswith("<|start|>assistant"):
        raise RuntimeError("generation prompt does not end with '<|start|>assistant'")


def render_probe(tokenizer: Any) -> str:
    """Render a fixed user turn at reasoning_effort medium and check the three template invariants."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Will it rain?"}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="medium",
    )
    if not isinstance(rendered, str):
        raise TypeError(f"chat template render returned {type(rendered).__name__}, expected a string")
    assert_reasoning_template(rendered)
    return rendered


def default_reasoning_effort() -> str:
    """``forecasting.prompts.REASONING_EFFORT`` when that module is importable, else medium."""
    try:
        prompts = importlib.import_module("forecasting.prompts")
    except ImportError:
        return "medium"
    effort = getattr(prompts, "REASONING_EFFORT", "medium")
    if not isinstance(effort, str) or not effort:
        return "medium"
    return effort


def throwaway_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Temporary prompt used only when ``forecasting.prompts`` is not in the checkout yet."""
    question = row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"row {row.get('id')!r} needs a question for the temporary prompt")
    due = row.get("forecast_due_date", "unspecified")
    return [
        {
            "role": "user",
            "content": (
                f"Forecast due date: {due}.\n\n"
                f"Question: {question}\n\n"
                "Give a probability between 0 and 1 that the answer is yes. "
                "Put only the decimal probability in <answer></answer> in your final answer."
            ),
        }
    ]


def message_builder(allow_throwaway: bool) -> tuple[Any, bool]:
    """``(build_messages, used_throwaway)``. Refuses to invent a prompt unless the flag is set."""
    try:
        prompts = importlib.import_module("forecasting.prompts")
    except ImportError:
        prompts = None
    if prompts is not None and hasattr(prompts, "build_messages"):
        return prompts.build_messages, False
    if allow_throwaway:
        logger.warning("forecasting.prompts is missing; using the temporary prompt")
        return throwaway_messages, True
    raise SystemExit(
        "forecasting.prompts.build_messages is not importable. "
        "Pass --allow-throwaway-prompt to use the temporary prompt."
    )


def validate_messages(messages: object, item_id: object) -> list[dict[str, Any]]:
    """A non-empty text chat. Image parts are refused: this run never sends them."""
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"prompt for {item_id!r} must be a non-empty message list")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"prompt for {item_id!r} has a message that is not a chat role")
        if not isinstance(message.get("content", ""), str):
            raise ValueError(f"prompt for {item_id!r} has non-text content")
    return messages


def coerce_label(value: object) -> int:
    """0 or 1. Booleans are rejected because ``True`` would score as a yes."""
    if isinstance(value, bool):
        raise ValueError(f"label must be 0 or 1, got {value!r}")
    if value in (0, 1):
        return int(value)
    if isinstance(value, float) and value in (0.0, 1.0):
        return int(value)
    raise ValueError(f"label must be 0 or 1, got {value!r}")


def assistant_channels(completion: object) -> tuple[str, str]:
    """``(content, reasoning_content)`` of the last assistant message."""
    if isinstance(completion, str) or not isinstance(completion, list) or not completion:
        raise TypeError("a completion must be a non-empty list of messages")
    for message in reversed(completion):
        if not isinstance(message, dict):
            raise TypeError("each completion message must be a mapping")
        if message.get("role") == "assistant":
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
            if not isinstance(content, str) or not isinstance(reasoning, str):
                raise TypeError("assistant content and reasoning_content must be strings")
            return content, reasoning
    raise ValueError("completion has no assistant message")


def channels_merged(content: str) -> bool:
    """True when the final channel still contains the reasoning-channel markup."""
    return any(token in content for token in ("to=self", "<|eom|>", "<|start|>assistant"))


def rollout_row(
    *,
    item_id: str,
    label: int,
    prompt: list[dict[str, Any]],
    reasoning_effort: str,
    completions: list[list[dict[str, str]]],
    finish_reasons: list[str],
    completion_tokens: list[int],
    prompt_tokens: int,
) -> dict[str, Any]:
    """One contract rollout row, plus the prompt length the pilot measures."""
    row = {
        "id": item_id,
        "label": label,
        "prompt": prompt,
        "reasoning_effort": reasoning_effort,
        "completions": completions,
        "finish_reasons": finish_reasons,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
    }
    validate_rollout(row)
    return row


def validate_rollout(row: dict[str, Any]) -> None:
    """The contract keys, with the three per-completion lists the same length."""
    missing = [key for key in _ROLLOUT_KEYS if key not in row]
    if missing:
        raise ValueError(f"rollout {row.get('id')!r} missing {missing}")
    if not isinstance(row["id"], str) or not row["id"]:
        raise ValueError(f"rollout id must be a non-empty string, got {row['id']!r}")
    coerce_label(row["label"])
    completions = row["completions"]
    if not isinstance(completions, list) or not completions:
        raise ValueError(f"rollout {row['id']!r} needs a non-empty completions list")
    if len(completions) != len(row["finish_reasons"]) or len(completions) != len(row["completion_tokens"]):
        raise ValueError(f"rollout {row['id']!r} completion fields differ in length")
    if not isinstance(row["prompt"], list) or not row["prompt"]:
        raise ValueError(f"rollout {row['id']!r} needs a non-empty prompt")
    if not isinstance(row["reasoning_effort"], str) or not row["reasoning_effort"]:
        raise ValueError(f"rollout {row['id']!r} needs a reasoning_effort string")


def training_rows_from_rollouts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Halo offline-GRPO rows whose reward is the paper log score of the final channel."""
    score = _scoring()
    built = []
    for row in rows:
        validate_rollout(row)
        label = coerce_label(row["label"])
        rewards = []
        for completion in row["completions"]:
            content, _reasoning = assistant_channels(completion)
            rewards.append(score.paper_log_reward(score.extract_probability(content), label))
        built.append(
            {
                "prompt": row["prompt"],
                "completions": row["completions"],
                "rewards": rewards,
                "reasoning_effort": row["reasoning_effort"],
            }
        )
    return built


def extrapolate_training_cost(
    groups: int,
    completions: int,
    batch_size: int,
    grad_accum: int,
    seconds_per_step: float,
    dollars_per_hour: float = H200_DOLLARS_PER_HOUR,
) -> dict[str, float]:
    """Optimizer steps, hours, and dollars. One step consumes ``batch_size * grad_accum`` completions."""
    if min(groups, completions, batch_size, grad_accum) < 1:
        raise ValueError("groups, completions, batch_size and grad_accum must be positive")
    if seconds_per_step < 0 or dollars_per_hour < 0:
        raise ValueError("seconds_per_step and dollars_per_hour must be >= 0")
    per_step = batch_size * grad_accum
    steps = math.ceil(groups * completions / per_step)
    hours = steps * seconds_per_step / 3600
    return {"steps": float(steps), "hours": hours, "dollars": hours * dollars_per_hour}


def _stamp_of(line: str) -> datetime | None:
    match = _STAMP.search(line)
    if match is None:
        return None
    stamped = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    if match.group(2):
        millis = match.group(2)[:3].ljust(3, "0")
        stamped = stamped.replace(microsecond=int(millis) * 1000)
    return stamped


def _clock_seconds(text: str) -> int:
    parts = [int(part) for part in text.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def _tqdm_gaps(text: str, n_losses: int) -> list[float]:
    """Per-step seconds from the training tqdm bar, ignoring dataset-loading bars."""
    elapsed: dict[int, int] = {}
    for match in _TQDM_ELAPSED.finditer(text):
        step, total = int(match.group(1)), int(match.group(2))
        if step < 1 or (n_losses and total != n_losses):
            continue
        seconds = _clock_seconds(match.group(3))
        if step not in elapsed or seconds < elapsed[step]:
            elapsed[step] = seconds
    ordered = [elapsed[step] for step in sorted(elapsed)]
    if len(ordered) < 2:
        return []
    return [float(ordered[0]), *[float(later - earlier) for earlier, later in zip(ordered, ordered[1:], strict=False)]]


def parse_train_log(text: str) -> dict[str, Any]:
    """Losses, step gaps, and the trainable-parameter line from a Halo ``run.log``."""
    losses = [float(value) for value in _LOSS_LINE.findall(text)]
    step_times = [_stamp_of(line) for line in text.splitlines() if _LOSS_LINE.search(line)]
    stamps = [stamp for stamp in step_times if stamp is not None]
    gaps = [(later - earlier).total_seconds() for earlier, later in zip(stamps, stamps[1:], strict=False)]
    if len(gaps) < 2:
        gaps = _tqdm_gaps(text, len(losses)) or gaps
    runtime = _TRAIN_RUNTIME.search(text)
    steps_per_second = _TRAIN_STEPS.search(text)
    trainable = _TRAINABLE.search(text)
    steady = gaps[1:] if len(gaps) >= 3 else gaps
    return {
        "losses": losses,
        "n_logged_steps": len(losses),
        "seconds_per_step_median": _median(steady) if steady else None,
        "seconds_per_step_mean": (sum(gaps) / len(gaps)) if gaps else None,
        "first_gap_seconds": gaps[0] if gaps else None,
        "train_runtime_seconds": float(runtime.group(1)) if runtime else None,
        "train_steps_per_second": float(steps_per_second.group(1)) if steps_per_second else None,
        "trainable_params": int(trainable.group(1).replace(",", "")) if trainable else None,
    }


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def classify_lora_names(names: list[str]) -> dict[str, Any]:
    """Count language-model LoRA pairs. Attention ``gate_proj`` and the vision tower are ignored."""
    pairs: set[tuple[str, str]] = set()
    projections: set[str] = set()
    layers: set[str] = set()
    ignored = 0
    for name in names:
        match = _LORA_PAIR.search(name)
        if match is None:
            if "lora_A" in name:
                ignored += 1
            continue
        layer, path, attn_proj, mlp_proj = match.group(1), match.group(2), match.group(3), match.group(4)
        projection = attn_proj or mlp_proj
        pairs.add((layer, path))
        layers.add(layer)
        projections.add(projection)
    return {
        "pairs": len(pairs),
        "layers": len(layers),
        "projections": sorted(projections),
        "n_projections": len(projections),
        "ignored_lora_a": ignored,
        "tensors": len(names),
    }


def lora_tensor_names(directory: Path) -> list[str]:
    """Every tensor name under ``directory``. Used on the training image, which has safetensors."""
    module = importlib.import_module("safetensors")
    files = sorted(directory.rglob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors under {directory}")
    names: list[str] = []
    for file in files:
        with module.safe_open(str(file), framework="pt", device="cpu") as handle:
            names.extend(handle.keys())
    return names


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSON objects, one per non-blank line."""
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write ``rows`` as JSONL, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def select_split(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Keep ``split`` when rows are marked. A file with no split field is already one split."""
    if not rows:
        raise ValueError(f"no rows to select for split {split!r}")
    marked = [row for row in rows if "split" in row]
    if not marked:
        return rows
    if len(marked) != len(rows):
        raise ValueError("either every row has split or none do")
    selected = [row for row in rows if row.get("split") == split]
    if not selected:
        raise ValueError(f"no rows with split {split!r}")
    return selected


def _message_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text", "")
                if not isinstance(text, str):
                    raise TypeError(f"content part text must be a string, got {type(text).__name__}")
                parts.append(text)
            else:
                raise TypeError(f"unexpected content part: {type(part).__name__}")
        return "".join(parts)
    raise TypeError(f"message content must be a string or parts list, got {type(value).__name__}")


def chat_completion(
    base_url: str,
    *,
    model: str,
    messages: list[dict[str, Any]],
    seed: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    reasoning_effort: str,
    timeout: float,
    attempts: int = 3,
) -> dict[str, Any]:
    """One chat completion. ``reasoning_effort`` is a template kwarg, not a date."""
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    payload = json.dumps(body).encode()
    url = base_url.rstrip("/") + "/chat/completions"
    last_error: Exception | None = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                decoded = json.loads(response.read().decode())
            return _completion_record(decoded)
        except urllib.error.HTTPError as exc:
            detail = redact(exc.read().decode(errors="replace")[:2000])
            last_error = RuntimeError(f"chat completion HTTP {exc.code}: {detail}")
            if exc.code not in {429, 500, 502, 503} or attempt + 1 == attempts:
                raise last_error from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
            if attempt + 1 == attempts:
                raise RuntimeError(f"chat completion failed after {attempts} attempts: {exc}") from exc
        time.sleep(2**attempt)
    raise RuntimeError(f"chat completion failed: {last_error}")


def _completion_record(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(f"chat completion returned no choices: {redact(json.dumps(payload)[:1000])}")
    choice = choices[0]
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        raise RuntimeError("chat completion message is not an object")
    usage = payload.get("usage") or {}
    if "completion_tokens" not in usage or "prompt_tokens" not in usage:
        raise RuntimeError(f"chat completion usage has no token counts: {usage!r}")
    reasoning = message.get("reasoning_content")
    if reasoning is None:
        reasoning = message.get("reasoning")
    finish = choice.get("finish_reason")
    return {
        "content": _message_text(message.get("content")),
        "reasoning_content": _message_text(reasoning),
        "finish_reason": finish if isinstance(finish, str) else "unknown",
        "prompt_tokens": int(usage["prompt_tokens"]),
        "completion_tokens": int(usage["completion_tokens"]),
    }


def complete_jobs(
    base_url: str,
    jobs: list[dict[str, Any]],
    *,
    workers: int,
    deadline: float,
    temperature: float,
    top_p: float,
    max_tokens: int,
    reasoning_effort: str,
    timeout: float,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Run jobs until ``deadline`` (``time.monotonic``). Returns results and error strings."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    lock = threading.Lock()
    next_index = 0

    def run() -> None:
        nonlocal next_index
        while True:
            if time.monotonic() >= deadline:
                return
            with lock:
                if next_index >= len(jobs):
                    return
                job = jobs[next_index]
                next_index += 1
            try:
                record = chat_completion(
                    base_url,
                    model=job["model"],
                    messages=job["messages"],
                    seed=job["seed"],
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                    timeout=timeout,
                )
            except Exception as exc:
                with lock:
                    errors.append(f"{job['key']}: {exc}")
                continue
            with lock:
                results[job["key"]] = record

    threads = [threading.Thread(target=run, name=f"chat-{index}") for index in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, errors


class VllmServer:
    """A local ``vllm serve`` process, killed with its process group."""

    def __init__(self, command: list[str], *, port: int, log_path: Path, boot_timeout: float) -> None:
        self.command = command
        self.port = port
        self.log_path = log_path
        self.boot_timeout = boot_timeout
        self.process: subprocess.Popen[bytes] | None = None
        self._log_handle: Any = None

    def __enter__(self) -> VllmServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()
        if exc is not None:
            logger.error("vLLM request path failed: %s", exc)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> None:
        """Start the server and block until ``/health`` returns 200 or the process exits."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        logger.info("starting vLLM: %s", " ".join(self.command))
        self.process = subprocess.Popen(
            self.command,
            cwd=str(_ROOT),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        deadline = time.monotonic() + self.boot_timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM exited during boot:\n{self.tail()}")
            if _health(self.port):
                logger.info("vLLM is up on port %s", self.port)
                return
            time.sleep(5)
        self.stop()
        raise RuntimeError(f"vLLM did not become healthy within {self.boot_timeout:.0f}s:\n{self.tail()}")

    def stop(self) -> None:
        """SIGTERM the process group, then SIGKILL if it is still alive."""
        process = self.process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=15)
            except ProcessLookupError:
                pass
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def tail(self) -> str:
        """Last lines of the server log, with tokens removed."""
        if not self.log_path.exists():
            return ""
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return redact("\n".join(lines[-80:]))


def _health(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def load_tokenizer(model: str, revision: str, template: Path) -> Any:
    """The checkpoint tokenizer with the run's chat template installed."""
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model, revision=revision)
    tokenizer.chat_template = template.read_text(encoding="utf-8")
    return tokenizer


def count_prompt_tokens(tokenizer: Any, messages: list[dict[str, Any]], reasoning_effort: str) -> int:
    """Token count of the rendered prompt, including the generation prefix."""
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    if hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    return len(encoded)


def prompt_warns_about_effort(messages: list[dict[str, Any]]) -> bool:
    """The template skips the kwarg line when the system text already says reasoning strength."""
    for message in messages:
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str) and "reasoning strength" in content.lower().replace(
            "reasoning effort", "reasoning strength"
        ):
            return True
    return False


def rollout_stats(rows: list[dict[str, Any]], *, generation_seconds: float, boot_seconds: float) -> dict[str, Any]:
    """Lengths, malformed rate, length-stop rate, and completion tokens per second."""
    if not rows:
        raise ValueError("no rollouts to summarize")
    score = _scoring()
    prompt_values = [float(row["prompt_tokens"]) for row in rows]
    completion_values = [float(token) for row in rows for token in row["completion_tokens"]]
    reasons = [reason for row in rows for reason in row["finish_reasons"]]
    probabilities = []
    merged = 0
    contents = 0
    sample: dict[str, str] | None = None
    for row in rows:
        for completion in row["completions"]:
            content, reasoning = assistant_channels(completion)
            probabilities.append(score.extract_probability(content))
            contents += 1
            if channels_merged(content):
                merged += 1
            if sample is None:
                sample = {"reasoning_content": reasoning[:240], "content": content[:240]}
    completion_total = sum(completion_values)
    return {
        "n_items": len(rows),
        "n_completions": contents,
        "prompt_tokens": percentiles(prompt_values),
        "completion_tokens": percentiles(completion_values),
        "finish_reason_length_rate": sum(reason == "length" for reason in reasons) / len(reasons),
        "malformed_rate": score.malformed_rate(probabilities),
        "parser_merged_rate": merged / contents,
        "completion_tokens_per_second": (completion_total / generation_seconds) if generation_seconds > 0 else None,
        "generation_seconds": generation_seconds,
        "boot_seconds": boot_seconds,
        "sample": sample,
    }


def _cache_snapshot(model: str, revision: str) -> Path:
    cache = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
    return cache / ("models--" + model.replace("/", "--")) / "snapshots" / revision


def _stored_size(path: Path) -> int:
    """Bytes on disk, following a symlink chain without trusting a logical ``stat`` size."""
    seen: set[Path] = set()
    current = path
    while current not in seen:
        seen.add(current)
        try:
            info = current.lstat()
        except OSError:
            return 0
        if not stat.S_ISLNK(info.st_mode):
            return info.st_size
        raw = os.readlink(current)
        current = Path(raw) if raw.startswith("/") else current.parent / raw
    return 0


def _safetensors_header(path: Path) -> bool:
    """True when the file opens as a safetensors header, not an Xet pointer."""
    try:
        with path.open("rb") as handle:
            prefix = handle.read(9)
    except OSError:
        return False
    if len(prefix) < 9:
        return False
    length = int.from_bytes(prefix[:8], "little")
    return 2 <= length <= 100_000_000 and prefix[8:9] == b"{"


def _weight_is_real(path: Path) -> bool:
    if _stored_size(path) < 1_000_000:
        return False
    if path.name.endswith(".safetensors"):
        return _safetensors_header(path)
    return True


def _drop_unmaterialized(snapshot: Path) -> list[str]:
    """Remove shard symlinks left by an Xet download so the next fetch writes the bytes."""
    if not snapshot.is_dir():
        return []
    removed = []
    for file in snapshot.iterdir():
        if file.name.startswith("."):
            continue
        heavy = file.name.endswith(".safetensors") or file.name == "tokenizer.json"
        if not heavy or _weight_is_real(file):
            continue
        blob = None
        if file.is_symlink():
            raw = os.readlink(file)
            blob = Path(raw) if raw.startswith("/") else file.parent / raw
        file.unlink()
        if blob is not None and not _weight_is_real(blob):
            blob.unlink(missing_ok=True)
        removed.append(file.name)
    return removed


def prefetch_checkpoint(model: str, revision: str, template: Path) -> dict[str, Any]:
    """Download the checkpoint into ``HF_HOME`` and check the chat template against it."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    removed = _drop_unmaterialized(_cache_snapshot(model, revision))
    hub = importlib.import_module("huggingface_hub")
    started = time.monotonic()
    path = hub.snapshot_download(model, revision=revision)
    small = [item.name for item in Path(path).glob("*.safetensors") if not _weight_is_real(item)]
    if small:
        raise RuntimeError(f"checkpoint shards are still pointers, not weights: {small}")
    measured = subprocess.run(["du", "-sbL", path], check=True, capture_output=True, text=True)
    rendered = render_probe(load_tokenizer(model, revision, template))
    return {
        "snapshot": path,
        "bytes": int(measured.stdout.split()[0]),
        "seconds": round(time.monotonic() - started, 3),
        "removed_pointers": removed,
        "template_ok": True,
        "rendered_tail": rendered[-120:],
    }


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {row["id"] for row in read_jsonl(path) if isinstance(row.get("id"), str)}


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def generate_rollouts(args: argparse.Namespace) -> dict[str, Any]:
    """Serve the model, sample groups, and write the rollout file plus the paper-log training rows."""
    rows = select_split(read_jsonl(args.data), args.split)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError(f"no rows in {args.data} for split {args.split!r}")
    builder, used_throwaway = message_builder(args.allow_throwaway_prompt)
    effort = args.reasoning_effort or default_reasoning_effort()
    prepared = []
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"row id must be a non-empty string, got {row.get('id')!r}")
        label = coerce_label(row.get("label"))
        messages = validate_messages(builder(row), row["id"])
        prepared.append({**row, "label": label, "messages": messages})
    if any(prompt_warns_about_effort(item["messages"]) for item in prepared):
        logger.warning("a system message already says reasoning strength; the template will skip the kwarg line")
    template = args.template or (_ROOT / CHAT_TEMPLATE)
    if args.out.exists() and not args.resume and not args.overwrite:
        raise SystemExit(f"{args.out} exists; pass --resume or --overwrite")
    if args.overwrite and args.out.exists():
        args.out.unlink()
    done = _done_ids(args.out) if args.resume else set()
    pending = [item for item in prepared if item["id"] not in done]
    logger.info(
        "items=%s pending=%s throwaway_prompt=%s effort=%s", len(prepared), len(pending), used_throwaway, effort
    )
    results: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    boot_seconds = 0.0
    generation_seconds = 0.0
    model_len = args.max_tokens
    adapter = resolve_adapter(args.adapter) if args.adapter else ""
    if pending:
        tokenizer = load_tokenizer(args.model, args.revision, template)
        if not args.skip_template_check:
            render_probe(tokenizer)
        longest = max(count_prompt_tokens(tokenizer, item["messages"], effort) for item in pending)
        model_len = context_length(longest, args.max_tokens)
        request_model = args.lora_name if adapter else args.served_model_name
        command = build_serve_command(
            model=args.model,
            revision=args.revision,
            template=str(template),
            served_model_name=args.served_model_name,
            port=args.port,
            max_model_len=model_len,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            adapter=adapter,
            lora_name=args.lora_name,
        )
        jobs = [
            {
                "key": f"{item['id']}\n{index}",
                "messages": item["messages"],
                "model": request_model,
                "seed": request_seed(item["id"], index, args.run_seed, per_sample=True),
            }
            for item in pending
            for index in range(args.completions)
        ]
        log_path = args.server_log or args.out.with_suffix(".vllm.log")
        boot_started = time.monotonic()
        with VllmServer(command, port=args.port, log_path=log_path, boot_timeout=args.boot_timeout) as server:
            boot_seconds = time.monotonic() - boot_started
            generation_started = time.monotonic()
            results, errors = complete_jobs(
                server.base_url,
                jobs,
                workers=args.workers,
                deadline=generation_started + args.max_generation_seconds,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                reasoning_effort=effort,
                timeout=args.request_timeout,
            )
            generation_seconds = time.monotonic() - generation_started
    written = 0
    for item in pending:
        records = []
        for index in range(args.completions):
            record = results.get(f"{item['id']}\n{index}")
            if record is None:
                break
            records.append(record)
        if len(records) != args.completions:
            continue
        row = rollout_row(
            item_id=item["id"],
            label=item["label"],
            prompt=item["messages"],
            reasoning_effort=effort,
            completions=[
                [
                    {
                        "role": "assistant",
                        "reasoning_content": record["reasoning_content"],
                        "content": record["content"],
                    }
                ]
                for record in records
            ],
            finish_reasons=[record["finish_reason"] for record in records],
            completion_tokens=[record["completion_tokens"] for record in records],
            prompt_tokens=max(record["prompt_tokens"] for record in records),
        )
        _append_jsonl(args.out, row)
        written += 1
    all_rows = read_jsonl(args.out) if args.out.exists() else []
    if not all_rows:
        detail = "\n".join(errors[:8])
        raise RuntimeError(f"no complete groups written. errors:\n{detail}")
    if written * 2 < len(pending):
        raise RuntimeError(f"only {written} of {len(pending)} pending groups completed")
    stats = rollout_stats(all_rows, generation_seconds=generation_seconds, boot_seconds=boot_seconds)
    stats.update(
        {
            "model": args.model,
            "revision": args.revision,
            "adapter": adapter,
            "reasoning_effort": effort,
            "throwaway_prompt": used_throwaway,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "completions": args.completions,
            "new_groups": written,
            "errors": errors[:20],
            "max_model_len": model_len,
            "lengths": choose_lengths(
                stats["prompt_tokens"], stats["completion_tokens"], stats["finish_reason_length_rate"]
            ),
        }
    )
    if args.train_out:
        write_jsonl(args.train_out, training_rows_from_rollouts(all_rows))
        stats["train_rows"] = len(all_rows)
        stats["train_out"] = str(args.train_out)
    if args.stats:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(stats) + "\n")
    return stats


def resolve_adapter(adapter: str) -> str:
    """A local directory, or a Hub repo id (optional ``@revision``) downloaded into the cache."""
    path = Path(adapter)
    if path.exists():
        return str(path.resolve())
    hub = importlib.import_module("huggingface_hub")
    repo, separator, revision = adapter.partition("@")
    if not separator:
        revision = ""
    return str(hub.snapshot_download(repo, revision=revision or None))


def _coerce_set(raw: str) -> object:
    if raw in {"true", "false"}:
        return raw == "true"
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    if re.fullmatch(r"-?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?", raw) and re.search(r"[.eE]", raw):
        return float(raw)
    return raw


def _overlay_cli(args: argparse.Namespace) -> None:
    if args.overlay_out is None:
        raise SystemExit("--overlay-out is required with --overlay-recipe")
    updates = {}
    for item in args.set or []:
        key, separator, raw = item.partition("=")
        if not separator or not key:
            raise SystemExit(f"--set must be key=value, got {item!r}")
        updates[key] = yaml_scalar(_coerce_set(raw))
    text = overlay_yaml_keys(args.overlay_recipe.read_text(encoding="utf-8"), updates)
    args.overlay_out.parent.mkdir(parents=True, exist_ok=True)
    args.overlay_out.write_text(text, encoding="utf-8")
    sys.stdout.write(f"wrote {args.overlay_out}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI for prefetch, rollout sampling, and recipe overlays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefetch-only", action="store_true")
    parser.add_argument("--overlay-recipe", type=Path)
    parser.add_argument("--overlay-out", type=Path)
    parser.add_argument("--set", action="append", default=None)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--train-out", type=Path)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--completions", type=int, default=DEFAULT_COMPLETIONS)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--served-model-name", default=MODEL_ID)
    parser.add_argument("--lora-name", default=LORA_NAME)
    parser.add_argument("--reasoning-effort", default="")
    parser.add_argument("--allow-throwaway-prompt", action="store_true")
    parser.add_argument("--max-generation-seconds", type=float, default=2400)
    parser.add_argument("--boot-timeout", type=float, default=1800)
    parser.add_argument("--request-timeout", type=float, default=900)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-template-check", action="store_true")
    args = parser.parse_args(argv)
    if args.overlay_recipe or args.prefetch_only:
        return args
    if args.data is None or args.out is None:
        parser.error("--data and --out are required unless --prefetch-only or --overlay-recipe")
    if args.completions < 1 or args.max_tokens < 1 or args.workers < 1:
        parser.error("--completions, --max-tokens and --workers must be >= 1")
    if args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("--temperature must be >= 0 and --top-p must be in (0, 1]")
    if args.overwrite:
        args.resume = False
    return args


def main(argv: list[str] | None = None) -> None:
    """Prefetch, overlay a recipe, or sample rollouts."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.overlay_recipe:
        _overlay_cli(args)
        return
    template = args.template or (_ROOT / CHAT_TEMPLATE)
    if args.prefetch_only:
        result = prefetch_checkpoint(args.model, args.revision, template)
        if args.stats:
            args.stats.parent.mkdir(parents=True, exist_ok=True)
            args.stats.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(result) + "\n")
        return
    generate_rollouts(args)


if __name__ == "__main__":
    main()
