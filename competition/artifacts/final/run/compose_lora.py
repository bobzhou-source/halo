"""Compose two PEFT LoRA adapters into one exact LoRA on the stock base.

A later stage trains adapter 2 on base+adapter 1 merged, so its model is W + s1*B1@A1 + s2*B2@A2. With equal scales
s = alpha/r, stacking A = [A1; A2] and B = [B1, B2] at rank r1+r2 with alpha = s*(r1+r2) gives exactly that sum.
Usage: python compose_lora.py ADAPTER1 ADAPTER2 OUT [SCALE2]  (SCALE2 multiplies adapter 2 lora_B)"""

import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

first, second, out = (Path(p) for p in sys.argv[1:4])
scale2 = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
c1 = json.loads((first / "adapter_config.json").read_text())
c2 = json.loads((second / "adapter_config.json").read_text())
for key in ("target_modules", "use_rslora", "use_dora", "rank_pattern", "alpha_pattern", "modules_to_save"):
    if c1.get(key) != c2.get(key):
        raise SystemExit(f"adapters differ in {key}: {c1.get(key)!r} vs {c2.get(key)!r}")
s1, s2 = c1["lora_alpha"] / c1["r"], c2["lora_alpha"] / c2["r"]
if s1 != s2:
    raise SystemExit(f"adapter scales differ: {s1} vs {s2}")
w1, w2 = load_file(first / "adapter_model.safetensors"), load_file(second / "adapter_model.safetensors")
if w1.keys() != w2.keys():
    raise SystemExit(f"adapter keys differ: {sorted(w1.keys() ^ w2.keys())[:5]}")
merged = {}
for key in w1:
    if ".lora_A." in key:
        merged[key] = torch.cat([w1[key], w2[key]], dim=0).contiguous()
    elif ".lora_B." in key:
        merged[key] = torch.cat([w1[key], (w2[key].float() * scale2).to(w2[key].dtype)], dim=1).contiguous()
    else:
        raise SystemExit(f"unexpected adapter tensor {key}")
rank = c1["r"] + c2["r"]
config = dict(c1, r=rank, lora_alpha=s1 * rank)
if float(config["lora_alpha"]).is_integer():
    config["lora_alpha"] = int(config["lora_alpha"])
out.mkdir(parents=True, exist_ok=True)
save_file(merged, out / "adapter_model.safetensors", metadata={"format": "pt"})
(out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
for extra in ("README.md",):
    if (first / extra).exists():
        shutil.copy(first / extra, out / extra)
sys.stdout.write(
    json.dumps(
        {
            "out": str(out),
            "tensors": len(merged),
            "r": rank,
            "lora_alpha": config["lora_alpha"],
            "base": config["base_model_name_or_path"],
            "revision": config.get("revision"),
        }
    )
    + "\n"
)
