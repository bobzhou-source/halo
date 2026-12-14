"""``patch_peft_lora_linear``: the fused LoRA node computes PEFT's forward and gradients, replays its dropout mask under
a checkpoint recompute, and leaves every call it cannot match (a hooked adapter, several active adapters) to PEFT."""

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.models.lora_linear import frozen_gate_projection, patch_peft_lora_linear, plan_projection_replay

IN, OUT, RANK, ALPHA = 24, 40, 4, 8
P = 0.25


@pytest.fixture(autouse=True)
def fused(monkeypatch):
    patch_peft_lora_linear()
    monkeypatch.setenv("HALO_LORA_FUSED_LINEAR", "1")


def _layer(dtype: torch.dtype, dropout: float = 0.0, shape: tuple[int, int] = (IN, OUT)) -> LoraLinear:
    torch.manual_seed(0)
    base = nn.Linear(*shape, bias=True, dtype=dtype).requires_grad_(False)
    layer = LoraLinear(
        base, "default", LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=dropout), r=RANK, lora_alpha=ALPHA
    )
    layer.to(dtype)
    # PEFT zeroes B, which would hide the adapter's whole contribution.
    nn.init.normal_(layer.lora_B["default"].weight)
    return layer


def _run(layer: LoraLinear, x: torch.Tensor, fused: bool, monkeypatch, seed: int = 1):
    monkeypatch.setenv("HALO_LORA_FUSED_LINEAR", "1" if fused else "0")
    x = x.detach().requires_grad_(True)
    torch.manual_seed(seed)
    out = layer(x)
    out.backward(torch.linspace(-1, 1, out.numel(), dtype=out.dtype).view_as(out))
    grads = (x.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad)
    layer.zero_grad(set_to_none=True)
    return out.detach(), grads


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_peft_without_dropout(dtype, monkeypatch):
    layer = _layer(dtype)
    x = torch.randn(3, 5, IN, dtype=dtype)
    out, grads = _run(layer, x, True, monkeypatch)
    ref_out, ref_grads = _run(layer, x, False, monkeypatch)
    tol = {"atol": 1e-5, "rtol": 1e-5} if dtype == torch.float32 else {"atol": 3e-2, "rtol": 1e-2}
    torch.testing.assert_close(out, ref_out, **tol)
    torch.testing.assert_close(grads[0], ref_grads[0], **tol)
    # scaling 2 is a power of two: the adapters' gradients are upstream's bit for bit.
    assert torch.equal(grads[1], ref_grads[1]) and torch.equal(grads[2], ref_grads[2])


def test_dropout_mask_matches_native_dropout(monkeypatch):
    """The node draws the mask ``native_dropout`` draws for the same seed, and its backward applies that mask."""
    layer = _layer(torch.float32, dropout=P)
    x = torch.randn(3, 5, IN)
    out, grads = _run(layer, x, True, monkeypatch, seed=7)

    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    ref_x = x.detach().requires_grad_(True)
    torch.manual_seed(7)
    dropped, _ = torch.native_dropout(ref_x, P, True)
    ref = layer.base_layer(ref_x) + F.linear(F.linear(dropped, a), b) * (ALPHA / RANK)
    ref.backward(torch.linspace(-1, 1, ref.numel()).view_as(ref))
    torch.testing.assert_close(out, ref.detach())
    torch.testing.assert_close(grads, (ref_x.grad, a.grad, b.grad))


def test_checkpoint_recompute_replays_the_mask(monkeypatch):
    layer = _layer(torch.float32, dropout=P)
    x = torch.randn(3, 5, IN, requires_grad=True)
    grads = []
    for wrap in (lambda t: layer(t), lambda t: checkpoint(layer, t, use_reentrant=False)):
        torch.manual_seed(3)
        wrap(x).square().sum().backward()
        grads.append((x.grad.clone(), layer.lora_A["default"].weight.grad.clone()))
        x.grad = None
        layer.zero_grad(set_to_none=True)
    torch.testing.assert_close(grads[0], grads[1], rtol=0, atol=0)


@pytest.mark.parametrize("reentrant", [False, True])
def test_projection_replay_keeps_the_widest_input_and_replays_dropout(monkeypatch, reentrant):
    first = _layer(torch.float32, dropout=P)
    second = _layer(torch.float32, dropout=P, shape=(OUT, IN))
    block = nn.Sequential(first, nn.Tanh(), second)
    block.gradient_checkpointing = True
    block._gradient_checkpointing_func = checkpoint
    x = torch.randn(7, IN, requires_grad=True)

    def run():
        torch.manual_seed(7)
        block.zero_grad(set_to_none=True)
        x.grad = None
        outputs = [block._gradient_checkpointing_func(block, x * factor, use_reentrant=reentrant) for factor in (1, 2)]
        sum(y.square().sum() for y in outputs).backward()
        return outputs, x.grad, [p.grad for p in block.parameters() if p.requires_grad], torch.rand(4)

    reference = run()
    cost = len(x) * (IN + RANK) * x.element_size()
    assert plan_projection_replay([block], len(x), cost - 1) == ([], 0)
    assert plan_projection_replay([block], len(x), cost) == ([second], cost)
    calls = []
    linear = F.linear

    def record(t, weight, bias=None):
        if weight is second.base_layer.weight:
            calls.append(t.shape)
        return linear(t, weight, bias)

    monkeypatch.setattr(F, "linear", record)
    torch.testing.assert_close(run(), reference, rtol=0, atol=0)
    assert len(calls) == 2


@pytest.mark.parametrize("reentrant", [True, False])
def test_frozen_gate_replay_does_not_share_outputs_between_microbatches(reentrant, monkeypatch):
    layer = nn.Module()
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = checkpoint
    layer.self_attn = nn.Module()
    gate = layer.self_attn.gate_proj = nn.Linear(IN, OUT, bias=False).requires_grad_(False)
    x = torch.randn(5, IN, requires_grad=True)
    expected = sum(gate(x * m).square().sum() for m in (1, 2))
    (grad,) = torch.autograd.grad(expected, x)
    size = len(x) * OUT * x.element_size()
    assert plan_projection_replay([layer], len(x), size - 1) == ([], 0)
    assert plan_projection_replay([layer], len(x), size) == ([gate], size)
    linear = F.linear
    calls = []

    def record(t, weight):
        calls.append(weight)
        return linear(t, weight)

    monkeypatch.setattr(F, "linear", record)
    loss = sum(
        layer._gradient_checkpointing_func(
            lambda t: frozen_gate_projection(gate, t).square().sum(), x * m, use_reentrant=reentrant
        )
        for m in (1, 2)
    )
    loss.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(x.grad, grad)
    assert len(calls) == 2


def test_eval_mode_skips_dropout(monkeypatch):
    layer = _layer(torch.float32, dropout=P).eval()
    x = torch.randn(2, IN)
    torch.testing.assert_close(_run(layer, x, True, monkeypatch)[0], _run(layer, x, False, monkeypatch)[0])


def test_hooked_adapter_still_runs_its_hook(monkeypatch):
    layer = _layer(torch.float32)
    calls = []
    layer.lora_A["default"].register_forward_hook(lambda *_: calls.append(1))
    _run(layer, torch.randn(2, IN), True, monkeypatch)
    assert calls == [1]


def test_several_active_adapters_sum_both(monkeypatch):
    layer = _layer(torch.float32)
    layer.update_layer("other", RANK, lora_alpha=ALPHA, config=LoraConfig(r=RANK, lora_alpha=ALPHA))
    nn.init.normal_(layer.lora_B["other"].weight)
    layer.set_adapter(["default", "other"])
    x = torch.randn(2, IN)
    out, _ = _run(layer, x, True, monkeypatch)
    ref, _ = _run(layer, x, False, monkeypatch)
    single = layer.base_layer(x) + sum(
        layer.lora_B[n](layer.lora_A[n](x)) * layer.scaling[n] for n in ("default", "other")
    )
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(out, single.detach())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
