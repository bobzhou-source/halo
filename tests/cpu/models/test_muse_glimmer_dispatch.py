#!/usr/bin/env python
"""When Muse Glimmer's norm and MLP leave upstream's forwards: the knob, the inputs that fall back, and the install. The
kernels themselves run in ``tests/gpu/kernels/test_muse_glimmer_kernels.py``."""

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import (
    UPSTREAM_CENTERED_NORM_FORWARD,
    UPSTREAM_MLP_FORWARD,
    apply_muse_glimmer_patches,
    uses_muse_glimmer_kernels,
)
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG

KNOB = "HALO_MUSE_GLIMMER_KERNELS"


@pytest.fixture(autouse=True)
def _installed():
    apply_muse_glimmer_patches()


def test_the_install_is_idempotent_and_replaces_both_forwards():
    apply_muse_glimmer_patches()
    assert modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward is muse_glimmer._centered_norm_forward
    assert modeling_muse_glimmer.MuseGlimmerTextMLP.forward is muse_glimmer._mlp_forward


def test_the_knob_is_on_by_default_and_read_per_call(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)
    assert uses_muse_glimmer_kernels()
    for value, expected in (("1", True), ("0", False), ("off", False)):
        monkeypatch.setenv(KNOB, value)
        assert uses_muse_glimmer_kernels() is expected


def _norm_and_mlp():
    config = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    torch.manual_seed(0)
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    with torch.no_grad():
        norm.weight.normal_(std=0.3)
    return norm, modeling_muse_glimmer.MuseGlimmerTextMLP(config), torch.randn(2, 5, config.hidden_size)


def test_off_cuda_both_run_upstreams_arithmetic():
    norm, mlp, x = _norm_and_mlp()
    assert torch.equal(norm(x), UPSTREAM_CENTERED_NORM_FORWARD(norm, x))
    assert torch.equal(mlp(x), UPSTREAM_MLP_FORWARD(mlp, x))


@pytest.mark.parametrize("knob", ["1", "0"])
def test_a_cuda_call_takes_the_kernels_only_under_the_knob(monkeypatch, knob):
    """The kernels stand in for their eager forms here; a CUDA tensor is what routes a call to them."""
    monkeypatch.setenv(KNOB, knob)
    monkeypatch.setattr(muse_glimmer, "_is_plain_cuda", lambda *_: True)
    kernel_calls = []

    def norm_kernel(rows, weight, eps, streams):
        kernel_calls.append(("norm", rows.shape, streams))
        return rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + eps) * (1 + weight)

    monkeypatch.setattr(muse_glimmer, "grouped_rms_norm", norm_kernel)
    norm, mlp, x = _norm_and_mlp()
    mlp.__dict__[muse_glimmer._GLU_COMBINE_ATTR] = lambda gate, up: kernel_calls.append("glu") or mlp.act_fn(gate) * up
    torch.testing.assert_close(norm(x), UPSTREAM_CENTERED_NORM_FORWARD(norm, x))
    torch.testing.assert_close(mlp(x), UPSTREAM_MLP_FORWARD(mlp, x))
    expected = [("norm", torch.Size([10, x.shape[-1]]), 1), "glu"] if knob == "1" else []
    assert kernel_calls == expected


def test_an_activation_the_combine_cannot_compute_runs_upstreams_mlp(monkeypatch):
    monkeypatch.setattr(muse_glimmer, "_is_plain_cuda", lambda *_: True)
    _, mlp, x = _norm_and_mlp()
    mlp.act_fn = torch.nn.ReLU()
    assert torch.equal(mlp(x), UPSTREAM_MLP_FORWARD(mlp, x))
    assert mlp.__dict__[muse_glimmer._GLU_COMBINE_ATTR] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
