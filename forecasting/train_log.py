"""Stdlib-only readers of training output: secret redaction, Halo ``run.log`` timings, LoRA tensor names.

The Modal launcher imports this module on the operator's machine, where numpy and torch may be absent.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

_SECRET = re.compile(
    r"hf_[A-Za-z0-9]+|sk-[A-Za-z0-9]+|Bearer [A-Za-z0-9._\-]+|(?i:api[_-]?key[\"']?\s*[:=]\s*[\"']?[^\s\"']+)"
)
_NUMBER = r"['\"]?([+-]?(?:\d+\.\d+|\d+)(?:[eE][+-]?\d+)?)"
_LOSS_LINE = re.compile(rf"""['"]loss['"]\s*:\s*{_NUMBER}""")
_TRAIN_RUNTIME = re.compile(rf"""['"]train_runtime['"]\s*:\s*{_NUMBER}""")
_TRAIN_STEPS = re.compile(rf"""['"]train_steps_per_second['"]\s*:\s*{_NUMBER}""")
_TRAINABLE = re.compile(r"trainable param(?:eter)?s\s*[:=]\s*([\d,]+)", re.IGNORECASE)
_TQDM_ELAPSED = re.compile(r"(\d+)/(\d+)\s+\[(\d+:\d+(?::\d+)?)<")
_STAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:,(\d+))?")
_LORA_PAIR = re.compile(
    r"language_model\.layers\.(\d+)\."
    r"(self_attn(?:\.original_attention)?\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    r"\.lora_A\b"
)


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


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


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
    """Every tensor name in the ``*.safetensors`` files under ``directory``, read from each file's JSON header."""
    files = sorted(directory.rglob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors under {directory}")
    names: list[str] = []
    for file in files:
        with file.open("rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(length))
        names.extend(name for name in header if name != "__metadata__")
    return names
