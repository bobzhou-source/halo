"""A loadable PEFT adapter from the Polyak EMA a training checkpoint keeps beside its trained weights."""

from __future__ import annotations

import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from halo.callbacks.polyak_ema import polyak_ema_state_path

ADAPTER_FILE = "adapter_model.safetensors"
EMA_ADAPTER_DIR = "ema-adapter"


def adapter_key(parameter_name: str) -> str:
    """The saved-adapter key of a live PEFT parameter: PEFT drops the adapter name on save."""
    return parameter_name.replace(".default.", ".")


def export_ema_adapter(checkpoint: Path) -> Path:
    """Write ``checkpoint/ema-adapter``, the checkpoint's adapter with every tensor replaced by its one-rank EMA, in
    the trained tensor's dtype; raises unless the EMA covers exactly the adapter's tensors at their shapes."""
    trained = load_file(str(checkpoint / ADAPTER_FILE))
    with safe_open(polyak_ema_state_path(str(checkpoint), 0, 1), framework="pt") as handle:
        shadows = {adapter_key(name): handle.get_tensor(name) for name in handle.keys()}  # noqa: SIM118
    if set(shadows) != set(trained):
        raise ValueError(
            f"{checkpoint} EMA and adapter hold different tensors: EMA only {sorted(set(shadows) - set(trained))[:3]}, "
            f"adapter only {sorted(set(trained) - set(shadows))[:3]}"
        )
    averaged = {}
    for key, tensor in trained.items():
        if shadows[key].shape != tensor.shape:
            raise ValueError(f"{key}: EMA shape {tuple(shadows[key].shape)} != adapter shape {tuple(tensor.shape)}")
        averaged[key] = shadows[key].to(tensor.dtype).contiguous()
    out = checkpoint / EMA_ADAPTER_DIR
    out.mkdir(exist_ok=True)
    save_file(averaged, str(out / ADAPTER_FILE), metadata={"format": "pt"})
    shutil.copy2(checkpoint / "adapter_config.json", out / "adapter_config.json")
    return out
