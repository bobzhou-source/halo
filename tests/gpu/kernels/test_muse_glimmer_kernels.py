#!/usr/bin/env python
"""Compare Muse Glimmer's fused norms and attention with upstream's forwards and backwards, including bf16 rounding
and the tiny model's checkpointed loss and gradients."""

import os
from unittest import mock

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels.muse_glimmer_attention import head_rms_rope, sigmoid_gate
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import UPSTREAM_CENTERED_NORM_FORWARD, apply_muse_glimmer_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG
from tests.common.numerics import fro_rel_err
from tests.gpu.kernels.test_frozen_head_loss import test_frozen_head_score_matches_stock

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


def test_sigmoid_gate_preserves_bf16_rounding() -> None:
    gen = torch.Generator(device="cuda").manual_seed(47)
    dtype = torch.bfloat16
    # Every finite logit covers the sigmoid's rounding breakpoints and both saturated tails.
    all_logits = torch.arange(2**16, device="cuda", dtype=torch.int32).to(torch.int16).view(dtype)
    logits = all_logits[all_logits.isfinite()]
    values = torch.randn(logits.shape, generator=gen, device="cuda", dtype=dtype)
    probe = torch.randn(logits.shape, generator=gen, device="cuda", dtype=dtype)

    for dv, dg in ((True, True), (True, False), (False, True)):
        values.requires_grad_(dv)
        logits.requires_grad_(dg)
        inputs = tuple(t for t in (values, logits) if t.requires_grad)
        fused = sigmoid_gate(values, logits)
        eager = values * logits.sigmoid()
        torch.testing.assert_close(fused, eager, atol=0, rtol=0)
        fused_grads = torch.autograd.grad(fused, inputs, probe)
        eager_grads = torch.autograd.grad(eager, inputs, probe)
        torch.testing.assert_close(fused_grads, eager_grads, atol=0, rtol=0)


def test_head_rms_rope_preserves_bf16_rounding() -> None:
    gen = torch.Generator(device="cuda").manual_seed(55)
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(with_scale=False).cuda()
    for width, heads, rope_batch, scale in ((32, 4, 1, 3.87), (128, 32, 2, 3.87), (128, 2, 2, 1.0)):
        b, t = 2, 19
        shape = (b, t, heads, width)

        def randn(shape):
            return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

        theta = randn((rope_batch, t, width)).float()
        # Nonidentical halves exercise the transposed rotation even beyond the usual duplicate-half table.
        cos, sin = theta.cos().bfloat16(), theta.sin().bfloat16()
        x = randn(shape).requires_grad_()
        probe = randn((b, heads, t, width)).transpose(1, 2)
        fused = head_rms_rope(x, cos, sin, norm.variance_epsilon, scale)
        normalized = muse_glimmer.UPSTREAM_RMS_NORM_FORWARD(norm, x.transpose(1, 2)) * scale
        eager, _ = modeling_muse_glimmer.apply_rotary_pos_emb(normalized, normalized, cos, sin)
        eager = eager.transpose(1, 2)
        assert fused.is_contiguous()
        assert fro_rel_err(fused, eager) < 5e-4
        fused_dx = torch.autograd.grad(fused, x, probe)[0]
        eager_dx = torch.autograd.grad(eager, x, probe)[0]
        assert fro_rel_err(fused_dx, eager_dx) < 5e-4

        # Unit rows normalize to +/-1 exactly in bf16. Only the scale and RoPE rounding remain.
        with torch.no_grad():
            units = (x.sign() + (x == 0)).bfloat16()
            expected = units.transpose(1, 2) * scale
            expected, _ = modeling_muse_glimmer.apply_rotary_pos_emb(expected, expected, cos, sin)
            actual = head_rms_rope(units, cos, sin, norm.variance_epsilon, scale)
            torch.testing.assert_close(actual.transpose(1, 2), expected, atol=0, rtol=0)


def test_bf16_attention_fuses_without_changing_the_backend() -> None:
    torch.manual_seed(57)
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG, attn_implementation="sdpa")
    rot = modeling_muse_glimmer.MuseGlimmerTextRotaryEmbedding(config).cuda()
    x = torch.randn(2, 11, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    probe = torch.randn_like(x)
    interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS
    for layer in (0, 3):
        attn = modeling_muse_glimmer.MuseGlimmerTextAttention(config, layer).cuda().bfloat16()
        with mock.patch.dict(os.environ, {KNOB: "1", "USE_HUB_KERNELS": "NO"}):
            warm_registered_kernels(attn)
        rotary = rot(x, torch.arange(x.size(1), device=x.device)[None]) if config.layer_rope_theta[layer] else None
        mask = torch.zeros((x.size(0), 1, x.size(1), x.size(1)), device=x.device, dtype=x.dtype)
        mask[..., -1] = float("-inf")
        with mock.patch.dict(os.environ, {KNOB: "0"}):
            eager, eager_weights = attn(x, rotary, mask)
        with (
            mock.patch.dict(os.environ, {KNOB: "1", "USE_HUB_KERNELS": "NO"}),
            mock.patch.object(interface, "get_interface", wraps=interface.get_interface) as dispatch,
            mock.patch.object(muse_glimmer, "head_rms_rope", wraps=head_rms_rope) as rope,
            mock.patch.object(muse_glimmer, "sigmoid_gate", wraps=sigmoid_gate) as gate,
        ):
            actual, weights = attn(x, rotary, mask)
        dispatch.assert_called_once_with("sdpa", modeling_muse_glimmer.eager_attention_forward)
        assert rope.call_count == (0 if rotary is None else 2)
        gate.assert_called_once()
        assert weights is eager_weights is None
        assert fro_rel_err(actual, eager) < 5e-3
        inputs = (x, attn.q_proj.weight, attn.k_proj.weight, attn.gate_proj.weight)
        grads = torch.autograd.grad(actual, inputs, probe)
        refs = torch.autograd.grad(eager, inputs, probe)
        assert max(fro_rel_err(dx, ref) for dx, ref in zip(grads, refs, strict=True)) < 8e-3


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
    record_check(checks, "sigmoid_gate_preserves_bf16_rounding", test_sigmoid_gate_preserves_bf16_rounding)
    record_check(checks, "head_rms_rope_preserves_bf16_rounding", test_head_rms_rope_preserves_bf16_rounding)
    record_check(
        checks,
        "bf16_attention_fuses_without_changing_the_backend",
        test_bf16_attention_fuses_without_changing_the_backend,
    )
    record_check(checks, "frozen_head_score_matches_stock", test_frozen_head_score_matches_stock)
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
