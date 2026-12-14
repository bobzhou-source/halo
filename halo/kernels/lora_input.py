"""Add a low-rank input gradient into the frozen linear's gradient under the forward dropout mask."""

import torch
import triton
import triton.language as tl


@triton.jit
def _masked_dx_kernel(dx, dr, a, mask, width, scale, R: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    rows = tl.program_id(0) * M + tl.arange(0, M)
    cols = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, R)
    offsets = rows[:, None] * width + cols[None, :]
    left = tl.load(dr + rows[:, None] * R + k[None, :])
    right = tl.load(a + k[:, None] * width + cols[None, :])
    base = tl.load(dx + offsets).to(tl.float32)
    keep = tl.load(mask + offsets).to(tl.float32)
    # Round at the same boundary as a separate bf16 matrix product.
    update = tl.dot(left, right).to(tl.bfloat16).to(tl.float32)
    tl.store(dx + offsets, base + update * scale * keep)


def add_masked_lora_input_grad_(
    dx: torch.Tensor, dr: torch.Tensor, a: torch.Tensor, mask: torch.Tensor, scale: float
) -> None:
    """Accumulate ``(dr @ a) * scale * mask`` in place, without writing the full adapter product to HBM."""
    rows, width = dx.shape
    rank = a.shape[0]
    if (
        not rows
        or rows % 64
        or width % 128
        or rank not in (16, 32, 64)
        or dx.numel() >= 2**31
        or not all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (dx, dr, a, mask))
    ):
        dx.addcmul_(dr @ a, mask.reshape_as(dx), value=scale)
        return
    _masked_dx_kernel[(rows // 64, width // 128)](dx, dr, a, mask, width, scale, rank, 64, 128)


def warm_lora_input_grad(device: torch.device, rank: int) -> None:
    """Compile the one aligned tile used at this rank without advancing the CUDA generator."""
    dx = torch.zeros((64, 128), device=device, dtype=torch.bfloat16)
    dr = dx.new_zeros(64, rank)
    a = dx.new_zeros(rank, 128)
    add_masked_lora_input_grad_(dx, dr, a, torch.ones_like(dx, dtype=torch.bool), 2.0)
