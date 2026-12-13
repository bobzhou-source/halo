#!/usr/bin/env python
"""Muse Glimmer's kernel forwards against upstream's: the centered norm against an fp64 copy of upstream's arithmetic,
forward and backward, at the tiny width, a width off the kernel's tile and the release's; then the tiny text model with
the kernels on and off, which must take the kernel path and land on upstream's loss and gradients. The GLU combine's
own numerics run in ``tests/gpu/kernels/test_fused_glu.py``."""

import os
from unittest import mock

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import UPSTREAM_CENTERED_NORM_FORWARD, apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.numerics import fro_rel_err

KNOB = "HALO_MUSE_GLIMMER_KERNELS"
# The tiny model's width, one off the kernel's 512 tile, and the release's.
WIDTHS = (128, 300, 6656)
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3}
STOCK_ERROR_RATIO = 1.5
MODEL_FP32_TOL = 1e-5


def _norm_outputs(width: int, dtype: torch.dtype, forward, *, exact: bool = False) -> list[torch.Tensor]:
    """Output, input gradient and weight gradient of a centered norm with a trained ``1 + w`` scale, its weight and
    input in ``dtype`` (``exact``: the same values in fp64)."""
    generator = torch.Generator(device="cuda").manual_seed(width)
    weight = (torch.randn(width, generator=generator, device="cuda") * 0.3).to(dtype)
    x = (torch.randn(2, 37, width, generator=generator, device="cuda") * 4).to(dtype)
    grad = torch.randn(2, 37, width, generator=generator, device="cuda").to(dtype)
    if exact:
        weight, x, grad = weight.double(), x.double(), grad.double()
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(width, eps=1e-6).to("cuda", weight.dtype)
    with torch.no_grad():
        norm.weight.copy_(weight)
    x.requires_grad_(True)
    out = forward(norm, x)
    out.backward(grad)
    assert out.dtype == x.dtype, f"output {out.dtype} where the input is {x.dtype}"
    return [out.detach(), x.grad, norm.weight.grad]


def test_centered_norm_matches_upstream(width: int, dtype: torch.dtype) -> None:
    reference = _norm_outputs(width, dtype, UPSTREAM_CENTERED_NORM_FORWARD, exact=True)
    kernel = _norm_outputs(width, dtype, muse_glimmer._centered_norm_forward)
    stock = _norm_outputs(width, dtype, UPSTREAM_CENTERED_NORM_FORWARD)
    for name, got, upstream, exact in zip(("out", "dx", "dweight"), kernel, stock, reference, strict=True):
        bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * fro_rel_err(upstream, exact))
        error = fro_rel_err(got, exact)
        assert error <= bound, f"{name} at width {width}, {dtype}: {error:.3g} over {bound:.3g}"


def test_weightless_head_norm() -> None:
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(with_scale=False).cuda()
    for heads in (2, 32):
        x = torch.randn(2, 193, heads, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        upstream = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD(norm, x.transpose(1, 2))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = norm(x.transpose(1, 2))
        grad = torch.randn_like(upstream)
        assert actual.dtype == upstream.dtype
        assert fro_rel_err(actual, upstream) < FLOORS[x.dtype]
        dx = torch.autograd.grad(actual, x, grad)[0]
        ref = torch.autograd.grad(upstream, x, grad)[0]
        assert fro_rel_err(dx, ref) < FLOORS[x.dtype]


def _model_loss_and_grads(model, input_ids, probe) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """A loss along a fixed direction: the final norm makes the squared mean nearly input-free, so its gradients
    would be cancellation noise."""
    model.zero_grad(set_to_none=True)
    hidden = model(input_ids=input_ids).last_hidden_state
    loss = (hidden.float() * probe).sum()
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def test_the_tiny_model_takes_the_kernels_and_lands_on_upstream() -> None:
    torch.manual_seed(0)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG, attn_implementation="sdpa")
    model = modeling_muse_glimmer.MuseGlimmerTextModel(config).cuda()
    with torch.no_grad():  # Upstream zero-initializes the 1 + w scales, which would leave dweight untested.
        for module in model.modules():
            if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
                module.weight.normal_(std=0.3)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    model.train()
    input_ids = torch.randint(0, config.vocab_size, (2, 64), device="cuda")
    probe = torch.randn(2, 64, config.hidden_size, device="cuda")

    with mock.patch.dict(os.environ, {KNOB: "0"}):
        stock_loss, stock_grads = _model_loss_and_grads(model, input_ids, probe)
    with (
        mock.patch.dict(os.environ, {KNOB: "1"}),
        mock.patch.object(muse_glimmer, "grouped_rms_norm", wraps=muse_glimmer.grouped_rms_norm) as norm_calls,
        mock.patch.object(muse_glimmer, "UPSTREAM_MLP_FORWARD", side_effect=AssertionError("MLP fell back")),
    ):
        loss, grads = _model_loss_and_grads(model, input_ids, probe)
    # Four sandwich norms per layer, each run again by the checkpointed backward.
    assert norm_calls.call_count == 8 * config.num_hidden_layers, norm_calls.call_count
    assert grads.keys() == stock_grads.keys()
    assert fro_rel_err(loss, stock_loss) <= MODEL_FP32_TOL, (loss, stock_loss)
    worst = max((fro_rel_err(grads[name], stock_grads[name]), name) for name in grads)
    assert worst[0] <= MODEL_FP32_TOL, f"gradient of {worst[1]} off by {worst[0]:.3g}"


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_muse_glimmer_patches()
    checks: dict[str, bool] = {}
    record_check(checks, "weightless_head_norm", test_weightless_head_norm)
    for width in WIDTHS:
        for dtype in FLOORS:
            record_check(
                checks,
                f"centered_norm_matches_upstream[{width}-{dtype}]",
                lambda: test_centered_norm_matches_upstream(width, dtype),
            )
    record_check(
        checks,
        "the_tiny_model_takes_the_kernels_and_lands_on_upstream",
        test_the_tiny_model_takes_the_kernels_and_lands_on_upstream,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
