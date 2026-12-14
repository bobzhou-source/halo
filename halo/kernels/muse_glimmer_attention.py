"""The bf16 pointwise pieces around Muse Glimmer's attention; the attention backend itself is unchanged."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

ROPE_HEAD_DIMS = (32, 64, 128, 256)
_GATE_BLOCK = 1024
_ROPE_ROWS = 8


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _sigmoid(x):
    # libdevice division can flush the subnormal tail that torch.sigmoid retains.
    reciprocal = tl.inline_asm_elementwise(
        "div.rn.f32 $0, 0f3f800000, $1;", "=r,r", [1.0 + libdevice.exp(-x)], dtype=tl.float32, is_pure=True, pack=1
    )
    return _bf16(reciprocal)


@triton.jit(do_not_specialize=["n"])
def _gate_fwd(x, gate, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x_i = tl.load(x + i, i < n, 0).to(tl.float32)
    s = _sigmoid(tl.load(gate + i, i < n, 0).to(tl.float32))
    tl.store(out + i, x_i * s, i < n)


@triton.jit(do_not_specialize=["n"])
def _gate_bwd(x, gate, grad, dx, dg, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    s = _sigmoid(tl.load(gate + i, i < n, 0).to(tl.float32))
    dy = tl.load(grad + i, i < n, 0).to(tl.float32)
    if dx is not None:
        tl.store(dx + i, dy * s, i < n)
    if dg is not None:
        x_i = tl.load(x + i, i < n, 0).to(tl.float32)
        # CUDA SigmoidBackward subtracts and multiplies in the input dtype.
        du = _bf16(dy * x_i)
        tl.store(dg + i, _bf16(du * _bf16(1.0 - s)) * s, i < n)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, gate):
        out = torch.empty_like(values)
        n = values.numel()
        _gate_fwd[(triton.cdiv(n, _GATE_BLOCK),)](values, gate, out, n, _GATE_BLOCK, enable_fp_fusion=False)
        ctx.save_for_backward(values if ctx.needs_input_grad[1] else None, gate)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        values, gate = ctx.saved_tensors
        dx = torch.empty_like(gate) if ctx.needs_input_grad[0] else None
        dg = torch.empty_like(gate) if ctx.needs_input_grad[1] else None
        n = gate.numel()
        _gate_bwd[(triton.cdiv(n, _GATE_BLOCK),)](
            values, gate, grad.contiguous(), dx, dg, n, _GATE_BLOCK, enable_fp_fusion=False
        )
        return dx, dg


def sigmoid_gate(values: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``values * gate.sigmoid()``, with contiguous bf16 operands of the same shape."""
    return _SigmoidGate.apply(values, gate)


@triton.jit
def _rope_indices(rows, cols, t, rope_batch_stride, HEADS: tl.constexpr, D: tl.constexpr):
    token = rows // HEADS
    batch = token // t
    seq = token % t
    rope = (batch.to(tl.int64) * rope_batch_stride + seq * D)[:, None] + cols[None, :]
    return rope, batch, seq


@triton.jit(do_not_specialize=["n", "t", "rope_batch_stride", "eps", "scale"])
def _rms_rope_fwd(
    x, cos, sin, y, irms, n, t, rope_batch_stride, eps, scale, HEADS: tl.constexpr, D: tl.constexpr, R: tl.constexpr
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, D // 2)
    offsets = rows[:, None].to(tl.int64) * D + cols[None, :]
    mask = rows[:, None] < n
    x0 = tl.load(x + offsets, mask, 0).to(tl.float32)
    x1 = tl.load(x + offsets + D // 2, mask, 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x0 * x0 + x1 * x1, 1) / D + eps)
    if irms is not None:
        tl.store(irms + rows, rstd, rows < n)
    z0 = _bf16(x0 * rstd[:, None])
    z1 = _bf16(x1 * rstd[:, None])
    z0 = _bf16(z0 * scale)
    z1 = _bf16(z1 * scale)
    rope, _, _ = _rope_indices(rows, cols, t, rope_batch_stride, HEADS, D)
    c0 = tl.load(cos + rope, mask, 0).to(tl.float32)
    c1 = tl.load(cos + rope + D // 2, mask, 0).to(tl.float32)
    s0 = tl.load(sin + rope, mask, 0).to(tl.float32)
    s1 = tl.load(sin + rope + D // 2, mask, 0).to(tl.float32)
    # The eager RoPE rounds each product before the sum; an FMA is not equivalent.
    tl.store(y + offsets, _bf16(z0 * c0) + _bf16(-z1 * s0), mask)
    tl.store(y + offsets + D // 2, _bf16(z1 * c1) + _bf16(z0 * s1), mask)


@triton.jit(do_not_specialize=["n", "t", "rope_batch_stride", "scale", "db", "dt", "dh", "dd"])
def _rms_rope_bwd(
    x,
    cos,
    sin,
    irms,
    grad,
    dx,
    n,
    t,
    rope_batch_stride,
    scale,
    db,
    dt,
    dh,
    dd,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, D // 2)
    rope, batch, seq = _rope_indices(rows, cols, t, rope_batch_stride, HEADS, D)
    dy = (batch.to(tl.int64) * db + seq.to(tl.int64) * dt + rows % HEADS * dh)[:, None] + cols[None, :] * dd
    mask = rows[:, None] < n
    dy0 = tl.load(grad + dy, mask, 0).to(tl.float32)
    dy1 = tl.load(grad + dy + D // 2 * dd, mask, 0).to(tl.float32)
    c0 = tl.load(cos + rope, mask, 0).to(tl.float32)
    c1 = tl.load(cos + rope + D // 2, mask, 0).to(tl.float32)
    s0 = tl.load(sin + rope, mask, 0).to(tl.float32)
    s1 = tl.load(sin + rope + D // 2, mask, 0).to(tl.float32)
    dz0 = _bf16(_bf16(dy0 * c0) + _bf16(dy1 * s1))
    dz1 = _bf16(_bf16(dy1 * c1) - _bf16(dy0 * s0))
    dz0 = _bf16(dz0 * scale)
    dz1 = _bf16(dz1 * scale)
    offsets = rows[:, None].to(tl.int64) * D + cols[None, :]
    x0 = tl.load(x + offsets, mask, 0).to(tl.float32)
    x1 = tl.load(x + offsets + D // 2, mask, 0).to(tl.float32)
    rstd = tl.load(irms + rows, rows < n, 0)
    dot = tl.sum(x0 * dz0 + x1 * dz1, 1) / D
    corr = (dot * rstd * rstd * rstd)[:, None]
    tl.store(dx + offsets, dz0 * rstd[:, None] - x0 * corr, mask)
    tl.store(dx + offsets + D // 2, dz1 * rstd[:, None] - x1 * corr, mask)


class _HeadRMSRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, eps, scale, save_stats):
        b, t, h, d = x.shape
        n = b * t * h
        out = torch.empty_like(x)
        irms = torch.empty(n, device=x.device, dtype=torch.float32) if save_stats else None
        rope_stride = 0 if cos.size(0) == 1 else t * d
        _rms_rope_fwd[(triton.cdiv(n, _ROPE_ROWS),)](
            x, cos, sin, out, irms, n, t, rope_stride, eps, scale, h, d, _ROPE_ROWS, enable_fp_fusion=False
        )
        if save_stats:
            ctx.save_for_backward(x, cos, sin, irms)
            ctx.scale = scale
            ctx.rope_stride = rope_stride
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, cos, sin, irms = ctx.saved_tensors
        b, t, h, d = x.shape
        n = b * t * h
        dx = torch.empty_like(x)
        _rms_rope_bwd[(triton.cdiv(n, _ROPE_ROWS),)](
            x,
            cos,
            sin,
            irms,
            grad,
            dx,
            n,
            t,
            ctx.rope_stride,
            ctx.scale,
            *grad.stride(),
            h,
            d,
            _ROPE_ROWS,
            enable_fp_fusion=False,
        )
        return dx, None, None, None, None, None


def head_rms_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float, scale: float) -> torch.Tensor:
    """Weightless RMSNorm, scalar scale, and rotate-half RoPE on contiguous bf16 [batch, time, heads, width]."""
    return _HeadRMSRoPE.apply(x, cos, sin, eps, scale, torch.is_grad_enabled() and x.requires_grad)


def warm_sigmoid_gate(device: torch.device) -> None:
    x = torch.ones(1, 9, _GATE_BLOCK, device=device, dtype=torch.bfloat16)
    gate = torch.ones_like(x)
    for train_x, train_gate in ((True, True), (True, False), (False, True)):
        x.requires_grad_(train_x)
        gate.requires_grad_(train_gate)
        out = sigmoid_gate(x, gate)
        torch.autograd.grad(out, tuple(t for t in (x, gate) if t.requires_grad), torch.ones_like(out))


def warm_head_rms_rope(device: torch.device, heads: int, width: int) -> None:
    x = torch.ones(2, 17, heads, width, device=device, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.ones((1, 17, width), device=device, dtype=x.dtype)
    sin = torch.zeros_like(cos)
    with torch.no_grad():
        head_rms_rope(x, cos, sin, 1e-6, 1.0)
    out = head_rms_rope(x, cos, sin, 1e-6, 1.0)
    torch.autograd.grad(out, x, torch.ones_like(out))
