"""Muse Glimmer's text decoder on Triton kernels, behind ``HALO_MUSE_GLIMMER_KERNELS``: the four ``1 + w`` sandwich
norms of every layer on the centered RMS norm kernel, and the SwiGLU on the fused GLU combine. Upstream's forwards are
the reference and the fallback for any call the kernels cannot take, so the knob off runs upstream's arithmetic."""

from __future__ import annotations

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.gated_residual import grouped_rms_norm
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_CENTERED_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward

_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# An MLP's combine, latched on its first call: an activation probe per call would cost a dozen launches.
_GLU_COMBINE_ATTR = "_halo_glu_combine"


def uses_muse_glimmer_kernels() -> bool:
    """Read per call, so a test or an A/B toggles without reinstalling."""
    return env_flag("HALO_MUSE_GLIMMER_KERNELS", True)


def _is_plain_cuda(*tensors: torch.Tensor) -> bool:
    """CUDA tensors that are neither DTensors nor other subclasses, which the kernels cannot read."""
    return all(type(t) in (torch.Tensor, nn.Parameter) and t.is_cuda for t in tensors)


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


def apply_muse_glimmer_patches() -> None:
    """Idempotent; a moved upstream signature raises."""
    norm, mlp = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm, modeling_muse_glimmer.MuseGlimmerTextMLP
    if norm.forward is _centered_norm_forward:
        return
    verify_upstream_parameters(norm.forward, ("self", "x"), "_centered_norm_forward")
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
    patch_layer_forward(norm, _centered_norm_forward)
    patch_layer_forward(mlp, _mlp_forward)
