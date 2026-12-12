"""PEFT's LoRA ``Linear`` forward as one autograd node, behind ``HALO_LORA_FUSED_LINEAR``: the scaling folds into the
up-projection GEMM's epilogue and the rank-wide gradients, and the dropout's backward into the input gradient's
accumulation. Upstream's forward is the reference and the fallback for any call the node cannot take."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward

# The forward PEFT ships, before patch_peft_lora_linear replaces it.
UPSTREAM_LORA_LINEAR_FORWARD = LoraLinear.forward

_PLAIN_TYPES = (torch.Tensor, nn.Parameter)


def uses_fused_lora_linear() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_LORA_FUSED_LINEAR", True)


class _FusedLoraLinear(torch.autograd.Function):
    """``linear(x, W, bias) + s * B(A(dropout(x)))`` holding what upstream's graph holds: the dropout output, its mask
    and the rank-wide activation. The dropout draws through ``native_dropout`` as ``nn.Dropout`` does on CUDA, so a
    checkpoint recompute replays its mask."""

    @staticmethod
    def forward(ctx, x, weight, bias, lora_a, lora_b, scaling: float, dropout_p: float):
        out = F.linear(x, weight, bias)
        dropped, mask = torch.native_dropout(x, dropout_p, True) if dropout_p > 0 else (x, None)
        rank = F.linear(dropped, lora_a)
        out.view(-1, out.shape[-1]).addmm_(rank.view(-1, rank.shape[-1]), lora_b.t(), alpha=scaling)
        ctx.save_for_backward(weight, lora_a, lora_b, dropped, mask, rank)
        ctx.scaling, ctx.dropout_p = scaling, dropout_p
        return out

    @staticmethod
    def backward(ctx, grad_out):
        weight, lora_a, lora_b, dropped, mask, rank = ctx.saved_tensors
        grad = grad_out.reshape(-1, grad_out.shape[-1])
        grad_x = grad_a = grad_b = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[3]:
            grad_rank = (grad @ lora_b).mul_(ctx.scaling)
        if ctx.needs_input_grad[4]:
            grad_b = (grad.t() @ rank.reshape(-1, rank.shape[-1])).mul_(ctx.scaling)
        if ctx.needs_input_grad[3]:
            grad_a = grad_rank.t() @ dropped.reshape(-1, dropped.shape[-1])
        if ctx.needs_input_grad[0]:
            grad_x = grad @ weight
            grad_dropped = grad_rank @ lora_a
            if mask is None:
                grad_x.add_(grad_dropped)
            else:
                grad_x.addcmul_(grad_dropped, mask.reshape(grad_x.shape), value=1.0 / (1.0 - ctx.dropout_p))
            grad_x = grad_x.view(*grad_out.shape[:-1], weight.shape[1])
        return grad_x, None, None, grad_a, grad_b, None, None


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _fused_adapter(layer: LoraLinear, x: torch.Tensor) -> str | None:
    """The one active vanilla adapter when the node computes upstream's forward for ``x``, else None: a frozen plain
    ``nn.Linear`` base, plain bias-free ``nn.Linear`` adapters on no hooks, and one dtype across input and weights,
    which autocast keeps when it runs in that dtype."""
    if layer.disable_adapters or layer.merged:
        return None
    active = [name for name in layer.active_adapters if name in layer.lora_A]
    if len(active) != 1 or active[0] in layer.lora_variant:
        return None
    name = active[0]
    base, lora_a, lora_b = layer.base_layer, layer.lora_A[name], layer.lora_B[name]
    if not all(type(m) is nn.Linear and not _has_hooks(m) for m in (base, lora_a, lora_b)) or lora_b.bias is not None:
        return None
    dropout = layer.lora_dropout[name]
    if type(dropout) not in (nn.Dropout, nn.Identity) or (type(dropout) is nn.Dropout and dropout.p >= 1):
        return None
    tensors = [x, base.weight, lora_a.weight, lora_b.weight] + ([] if base.bias is None else [base.bias])
    if not all(type(t) in _PLAIN_TYPES and t.dtype == x.dtype for t in tensors):
        return None
    if base.weight.requires_grad or (base.bias is not None and base.bias.requires_grad):
        return None
    device = x.device.type
    if torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) != x.dtype:
        return None
    return name


def _lora_linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    name = None if args or kwargs or not uses_fused_lora_linear() else _fused_adapter(self, x)
    if name is None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    base, dropout = self.base_layer, self.lora_dropout[name]
    dropout_p = dropout.p if type(dropout) is nn.Dropout and dropout.training else 0.0
    return _FusedLoraLinear.apply(
        x, base.weight, base.bias, self.lora_A[name].weight, self.lora_B[name].weight, self.scaling[name], dropout_p
    )


def patch_peft_lora_linear() -> None:
    """Idempotent."""
    patch_layer_forward(LoraLinear, _lora_linear_forward)
