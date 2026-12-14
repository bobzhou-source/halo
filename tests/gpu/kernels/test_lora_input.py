#!/usr/bin/env python
"""Check the adapter contribution and dropout mask in the fused LoRA input gradient."""

import torch

from halo.kernels.lora_input import add_masked_lora_input_grad_, warm_lora_input_grad
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err


def test_masked_input_gradient(rank: int, rows: int, width: int) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(rank)
    warm_lora_input_grad(device, rank)
    dr, a, dx = (
        torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)
        for shape in ((rows, rank), (rank, width), (rows, width))
    )
    mask = torch.rand(dx.shape, generator=generator, device=device) > 0.05
    scale = 1 / 0.95
    ref = dx.addcmul(dr @ a, mask, value=scale)
    unchanged = dx[~mask]
    add_masked_lora_input_grad_(dx, dr, a, mask.view(1, rows, width), scale)
    assert torch.equal(dx[~mask], unchanged)
    assert fro_rel_err(dx, ref) < 0.004


@gpu_test_main(exact_world_size=1, prefix="lora_input", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    for rank, rows, width in ((16, 64, 256), (32, 128, 128), (64, 256, 6656), (64, 137, 300)):
        record_check(
            checks,
            f"masked_dx[{rank}-{rows}-{width}]",
            lambda: test_masked_input_gradient(rank, rows, width),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
