"""PEFT's LoRA ``Linear`` forward as one autograd node, behind ``HALO_LORA_FUSED_LINEAR``: the scaling folds into the
up-projection GEMM's epilogue and the rank-wide gradients, and the dropout's backward into the input gradient's
accumulation. Upstream's forward is the reference and the fallback for any call the node cannot take."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn

from halo.env import env_flag
from halo.kernels.lora_input import add_masked_lora_input_grad_, warm_lora_input_grad
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward, scoped_checkpoint_func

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
    def forward(ctx, x, weight, bias, lora_a, lora_b, scaling: float, dropout_p: float, slot, masked_dx):
        # Draw even on replay: backward needs the dropped input for dA, and the next adapter needs its own mask.
        dropped, mask = torch.native_dropout(x, dropout_p, True) if dropout_p > 0 else (x, None)
        if slot:
            out, rank = slot["projection"]
        else:
            out = F.linear(x, weight, bias)
            rank = F.linear(dropped, lora_a)
            out.view(-1, out.shape[-1]).addmm_(rank.view(-1, rank.shape[-1]), lora_b.t(), alpha=scaling)
            if slot is not None:
                # A reference to the returned tensor itself would keep the checkpoint graph alive.
                slot["projection"] = out.detach(), rank
        ctx.save_for_backward(weight, lora_a, lora_b, dropped, mask, rank)
        ctx.scaling, ctx.dropout_p, ctx.masked_dx = scaling, dropout_p, masked_dx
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
            if mask is None:
                grad_x.addmm_(grad_rank, lora_a)
            elif ctx.masked_dx:
                add_masked_lora_input_grad_(grad_x, grad_rank, lora_a, mask, 1.0 / (1.0 - ctx.dropout_p))
            else:
                grad_x.addcmul_(grad_rank @ lora_a, mask.reshape_as(grad_x), value=1.0 / (1.0 - ctx.dropout_p))
            grad_x = grad_x.view(*grad_out.shape[:-1], weight.shape[1])
        return grad_x, None, None, grad_a, grad_b, None, None, None, None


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
    if type(dropout) not in (nn.Dropout, nn.Identity) or _has_hooks(dropout) or lora_a.bias is not None:
        return None
    if type(dropout) is nn.Dropout and (dropout.p >= 1 or dropout.inplace):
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


def warm_lora_input_gradients(model: nn.Module) -> None:
    """Enable the masked input-gradient kernel only on adapters warmed on this device at load."""
    if not uses_fused_lora_linear():
        return
    warmed = set()
    for module in model.modules():
        if type(module) is not LoraLinear or type(module.base_layer) is not nn.Linear:
            continue
        weight = module.base_layer.weight
        if not weight.is_cuda or weight.dtype != torch.bfloat16:
            continue
        name = _fused_adapter(module, weight)
        if name is None or type(module.lora_dropout[name]) is not nn.Dropout:
            continue
        rank = module.lora_A[name].out_features
        if rank not in (16, 32, 64) or torch.cuda.get_device_capability(weight.device)[0] < 9:
            continue
        key = (weight.device, rank)
        if key not in warmed:
            warm_lora_input_grad(*key)
            warmed.add(key)
        module._halo_masked_dx = key


def _lora_linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    name = None if args or kwargs or not uses_fused_lora_linear() else _fused_adapter(self, x)
    if name is None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    base, dropout = self.base_layer, self.lora_dropout[name]
    dropout_p = dropout.p if type(dropout) is nn.Dropout and dropout.training else 0.0
    scope = active_recompute_scope() if self.__dict__.get("_halo_cache_projection") else None
    slot = scope.slot(self, "projection") if scope is not None and scope.grad_enabled else None
    return _FusedLoraLinear.apply(
        x,
        base.weight,
        base.bias,
        self.lora_A[name].weight,
        self.lora_B[name].weight,
        self.scaling[name],
        dropout_p,
        slot,
        x.dtype == torch.bfloat16
        and self.__dict__.get("_halo_masked_dx") == (x.device, self.lora_A[name].out_features),
    )


class _FrozenGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, slot):
        ctx.save_for_backward(weight)
        if not slot:
            slot["gate"] = F.linear(x, weight)
        return slot["gate"].detach()

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        return grad @ weight, None, None


def _plain_gate(gate: nn.Module) -> bool:
    return (
        type(gate) is nn.Linear
        and gate.bias is None
        and type(gate.weight) is nn.Parameter
        and not gate.weight.requires_grad
        and not _has_hooks(gate)
        and "forward" not in vars(gate)
    )


def frozen_gate_projection(gate: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Replay a frozen attention gate without repeating its projection or retaining its input."""
    if gate.__dict__.get("_halo_cache_projection") and _plain_gate(gate) and x.dtype == gate.weight.dtype:
        scope = active_recompute_scope()
        if scope is not None and scope.grad_enabled:
            return _FrozenGate.apply(x, gate.weight, scope.slot(gate, "gate"))
    return gate(x)


def plan_projection_replay(layers: list[nn.Module], tokens: int, budget: int) -> tuple[list[nn.Module], int]:
    """Keep projection outputs and rank activations within the spare bytes of a fixed-shape decoder. Each projection
    runs once per layer on all tokens. Wider inputs save more multiply-adds per byte of output."""
    candidates = []
    for layer in layers:
        if not layer.gradient_checkpointing:
            continue
        gate = getattr(getattr(layer, "self_attn", None), "gate_proj", None)
        if _plain_gate(gate):
            size = tokens * gate.out_features * gate.weight.element_size()
            candidates.append((gate.in_features, size, layer, gate))
        for module in layer.modules():
            if type(module) is not LoraLinear or type(module.base_layer) is not nn.Linear:
                continue
            weight = module.base_layer.weight
            name = _fused_adapter(module, weight)
            if name is not None:
                rank = module.lora_A[name].out_features
                size = tokens * (module.out_features + rank) * weight.element_size()
                candidates.append((module.in_features, size, layer, module))

    used = 0
    selected = []
    for _, size, layer, module in sorted(candidates, key=lambda item: item[0], reverse=True):
        if used + size <= budget:
            layer._gradient_checkpointing_func = scoped_checkpoint_func(layer._gradient_checkpointing_func)
            module._halo_cache_projection = True
            selected.append(module)
            used += size
    return selected, used


def patch_peft_lora_linear() -> None:
    """Idempotent."""
    patch_layer_forward(LoraLinear, _lora_linear_forward)
