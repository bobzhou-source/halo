"""The exported EMA adapter holds the checkpoint's shadow under the saved-adapter keys, in the trained dtype."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from forecasting.ema_adapter import ADAPTER_FILE, export_ema_adapter
from halo.callbacks.polyak_ema import polyak_ema_state_path

_KEY = "base_model.model.layers.0.q_proj.lora_A.weight"


def _checkpoint(tmp_path, shadow_name, shadow):
    save_file({_KEY: torch.zeros(2, 3, dtype=torch.bfloat16)}, str(tmp_path / ADAPTER_FILE))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": 2}))
    ema = tmp_path / "polyak_ema"
    ema.mkdir()
    save_file({shadow_name: shadow}, polyak_ema_state_path(str(tmp_path), 0, 1))
    return tmp_path


def test_the_ema_adapter_carries_the_shadow_under_the_adapter_key(tmp_path):
    shadow = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 4
    out = export_ema_adapter(_checkpoint(tmp_path, _KEY.replace("lora_A.", "lora_A.default."), shadow))
    exported = load_file(str(out / ADAPTER_FILE))
    assert exported[_KEY].dtype == torch.bfloat16
    assert torch.equal(exported[_KEY], shadow.to(torch.bfloat16))
    assert json.loads((out / "adapter_config.json").read_text()) == {"r": 2}


def test_an_ema_that_misses_an_adapter_tensor_raises(tmp_path):
    checkpoint = _checkpoint(tmp_path, "base_model.model.layers.0.k_proj.lora_A.default.weight", torch.zeros(2, 3))
    with pytest.raises(ValueError, match="different tensors"):
        export_ema_adapter(checkpoint)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
