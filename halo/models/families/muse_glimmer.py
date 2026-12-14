"""Muse Glimmer's fused text-decoder norms, SwiGLU and pointwise attention operations.
``HALO_MUSE_GLIMMER_KERNELS=0`` runs upstream's forwards."""

from __future__ import annotations

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.gated_residual import grouped_rms_norm
from halo.kernels.muse_glimmer_attention import (
    ROPE_HEAD_DIMS,
    head_rms_rope,
    sigmoid_gate,
    warm_head_rms_rope,
    warm_sigmoid_gate,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.lora_linear import frozen_gate_projection
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
_UPSTREAM_ROPE = modeling_muse_glimmer.apply_rotary_pos_emb

_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# An MLP's combine, latched on its first call: an activation probe per call would cost a dozen launches.
_GLU_COMBINE_ATTR = "_halo_glu_combine"


def uses_muse_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _is_plain_cuda(*tensors: torch.Tensor) -> bool:
    """CUDA tensors that are neither DTensors nor other subclasses, which the kernels cannot read."""
    return all(type(t) in (torch.Tensor, nn.Parameter) and t.is_cuda for t in tensors)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Normalize the projected heads in their contiguous [batch, time, heads, width] layout."""
    if (
        self.with_scale
        or hidden_states.ndim != 4
        or not uses_muse_glimmer_kernels()
        or not _is_plain_cuda(hidden_states)
        or hidden_states.dtype not in _KERNEL_DTYPES
    ):
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    heads = hidden_states.transpose(1, 2)
    return nn.functional.rms_norm(heads, (heads.size(-1),), eps=self.variance_epsilon).transpose(1, 2)


def _centered_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Upstream's ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` in fp32, stored in ``x``'s dtype, as one launch a direction.
    The graph holds ``x`` and one fp32 scale a row instead of upstream's fp32 copies of the row."""
    if not (uses_muse_glimmer_kernels() and _is_plain_cuda(x, self.weight) and x.dtype in _KERNEL_DTYPES):
        return UPSTREAM_CENTERED_NORM_FORWARD(self, x)
    return grouped_rms_norm(x.reshape(-1, x.shape[-1]), self.weight, self.eps, 1).view(x.shape)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``down_proj(act_fn(gate_proj(x)) * up_proj(x))`` with the activation and product in one fp32 launch a direction,
    for an activation the fused combine computes exactly; any other runs upstream's forward."""
    if _GLU_COMBINE_ATTR not in self.__dict__:
        setattr(self, _GLU_COMBINE_ATTR, resolve_fused_glu_mul(self.act_fn))
    combine: GluCombine | None = self.__dict__[_GLU_COMBINE_ATTR]
    if combine is None or not uses_muse_glimmer_kernels():
        return UPSTREAM_MLP_FORWARD(self, x)
    gate, up = self.gate_proj(x), self.up_proj(x)
    if not _is_plain_cuda(gate, up):
        return self.down_proj(self.act_fn(gate) * up)
    return self.down_proj(combine(gate, up))


def _stock_rope_active() -> bool:
    return not env_flag("USE_HUB_KERNELS", True) and modeling_muse_glimmer.apply_rotary_pos_emb is _UPSTREAM_ROPE


def _can_fuse_rope(norm, query, key, cos, sin) -> bool:
    b, t, _, d = query.shape
    return (
        d in ROPE_HEAD_DIMS
        and query.numel() > 0
        and _stock_rope_active()
        and getattr(norm.forward, "__func__", None) is _rms_norm_forward
        and not norm.with_scale
        and not (norm._forward_hooks or norm._forward_pre_hooks or norm._backward_hooks or norm._backward_pre_hooks)
        and _is_plain_cuda(query, key, cos, sin)
        and cos.shape == sin.shape
        and cos.ndim == 3
        and cos.size(0) in (1, b)
        and cos.shape[1:] == (t, d)
        and not (cos.requires_grad or sin.requires_grad)
        and all(
            x.device == query.device and x.dtype == torch.bfloat16 and x.is_contiguous()
            for x in (query, key, cos, sin)
        )
    )


def _attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
    # Keep upstream's cache/deprecation path and don't bypass projection sharding or compiled graphs.
    if (
        not self.training
        or hidden_states.ndim != 3
        or cache is not None
        or "past_key_values" in kwargs
        or not uses_muse_glimmer_kernels()
        or torch.version.hip is not None
        or torch.compiler.is_compiling()
        or (
            hidden_states.dtype != torch.bfloat16
            and not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
        )
        or not _is_plain_cuda(
            hidden_states,
            getattr(self.gate_proj, "weight", None),
            getattr(self.q_proj, "weight", None),
            getattr(self.k_proj, "weight", None),
        )
    ):
        return UPSTREAM_ATTENTION_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    # Match upstream's projections, backend lookup, mask/kwargs and output layout. Only the operators immediately
    # before and after the backend can change.
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query = self.q_proj(hidden_states).view(hidden_shape)
    key = self.k_proj(hidden_states).view(hidden_shape)
    value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    if position_embeddings is not None and _can_fuse_rope(self.qk_norm, query, key, *position_embeddings):
        cos, sin = position_embeddings
        eps = self.qk_norm.variance_epsilon
        query = head_rms_rope(query, cos, sin, eps, self.qk_scale_factor).transpose(1, 2)
        key = head_rms_rope(key, cos, sin, eps, 1.0).transpose(1, 2)
    else:
        query = self.qk_norm(query.transpose(1, 2)) * self.qk_scale_factor
        key = self.qk_norm(key.transpose(1, 2))
        if position_embeddings is not None:
            query, key = modeling_muse_glimmer.apply_rotary_pos_emb(query, key, *position_embeddings)

    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    output, weights = attention_interface(
        self,
        query,
        key,
        value,
        attention_mask,
        dropout=self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    output = output.reshape(*input_shape, -1).contiguous()
    gate = frozen_gate_projection(self.gate_proj, hidden_states)
    if (
        _is_plain_cuda(output, gate)
        and output.dtype == gate.dtype == torch.bfloat16
        and output.device == gate.device
        and output.shape == gate.shape
        and gate.is_contiguous()
        and gate.numel() > 0
    ):
        output = sigmoid_gate(output, gate)
    else:
        output = output * torch.sigmoid(gate)
    return self.o_proj(output), weights


def _warm_attention_kernels(model: nn.Module) -> None:
    if not uses_muse_glimmer_kernels() or torch.version.hip is not None or not torch.cuda.is_available():
        return
    devices = set()
    layouts = set()
    rotary = _stock_rope_active()
    for module in model.modules():
        if not isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
            continue
        gate, q, k = module.gate_proj.weight, module.q_proj.weight, module.k_proj.weight
        if not _is_plain_cuda(gate, q, k):
            continue
        devices.add(gate.device)
        width = module.head_dim
        if rotary and width in ROPE_HEAD_DIMS and module.config.layer_rope_theta[module.layer_idx]:
            for weight in (q, k):
                layouts.add((weight.device, weight.size(0) // width, width))
    for device in devices:
        with torch.cuda.device(device):
            warm_sigmoid_gate(device)
    for device, heads, width in layouts:
        with torch.cuda.device(device):
            warm_head_rms_rope(device, heads, width)


def apply_muse_glimmer_patches() -> None:
    """Idempotent; a moved upstream signature raises."""
    norm, mlp = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, modeling_muse_glimmer.MuseGlimmerTextMLP
    if norm.forward is _centered_norm_forward:
        return
    verify_upstream_parameters(norm.forward, ("self", "x"), "_centered_norm_forward")
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
    rms = modeling_muse_glimmer.MuseGlimmerRMSNorm
    attention = modeling_muse_glimmer.MuseGlimmerTextAttention
    verify_upstream_parameters(rms.forward, ("self", "hidden_states"), "_rms_norm_forward")
    verify_upstream_parameters(
        attention.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "_attention_forward",
    )
    patch_layer_forward(rms, _rms_norm_forward)
    patch_layer_forward(norm, _centered_norm_forward)
    patch_layer_forward(mlp, _mlp_forward)
    patch_layer_forward(attention, _attention_forward)
    register_kernel_warmup(_warm_attention_kernels)
