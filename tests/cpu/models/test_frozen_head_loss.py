#!/usr/bin/env python
"""Chunked frozen-head scoring against the dense causal loss and token metrics."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, shift_labels_left
from halo.models.forward_capture import capturing_forward_outputs
from halo.models.frozen_head_loss import frozen_head_loss
from halo.models.head_transform import HeadTransform, resolve_head_transform
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


@pytest.mark.parametrize("num_items", [None, 11])
def test_chunked_loss_and_hidden_gradient_match_muse_glimmer(num_items):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    head = model.get_output_embeddings().requires_grad_(False)
    transform = resolve_head_transform(model)
    inputs = torch.arange(1, 16).reshape(3, 5)
    labels = torch.tensor(
        [
            [1, 2, LABEL_IGNORE_INDEX, 4, 5],
            [6, 7, LABEL_IGNORE_INDEX, 9, LABEL_IGNORE_INDEX],
            [LABEL_IGNORE_INDEX] * 5,
        ]
    )
    denominator = torch.tensor(num_items) if num_items is not None else None
    with capturing_forward_outputs(model.model, lambda out: out.last_hidden_state) as captured:
        stock = model(input_ids=inputs, labels=labels, use_cache=False, num_items_in_batch=denominator)
    (hidden,) = captured
    loss, correct, entropy, count = frozen_head_loss(
        hidden, head, transform, shift_labels_left(labels), denominator, chunk_rows=2
    )

    torch.testing.assert_close(loss, stock.loss)
    grad_seed = loss.new_tensor(-1.7)
    (expected_grad,) = torch.autograd.grad(stock.loss, hidden, grad_outputs=grad_seed)
    (actual_grad,) = torch.autograd.grad(loss, hidden, grad_outputs=grad_seed)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-5)
    assert head.weight.grad is None

    logits = stock.logits[:, :-1].detach().float()
    mask = labels[:, 1:] != LABEL_IGNORE_INDEX
    assert count.item() == 5
    assert correct.item() == ((logits.argmax(dim=-1) == labels[:, 1:]) & mask).sum().item()
    torch.testing.assert_close(entropy, (entropy_from_logits(logits) * mask).sum())
    assert not any(metric.requires_grad for metric in (correct, entropy, count))


def test_bf16_projection_caps_before_fp32_loss_and_entropy():
    head = nn.Linear(3, 5, bias=False).requires_grad_(False)
    head.weight.copy_(
        torch.tensor([[3.0, -1.0, 1.0], [-2.0, 2.0, 1.0], [0.5, 1.0, -1.0], [0.125, -1.0, 4.0], [-4.0, 0.5, 2.0]])
    )
    hidden = torch.tensor(
        [
            [[15.0, -2.0, 0.5], [4.0, -5.0, 0.0], [0.25, 0.25, 0.5]],
            [[0.5, 0.25, 2.0], [-2.0, 0.5, -1.0], [0.0, 0.0, 1.0]],
        ],
        requires_grad=True,
    )
    targets = torch.tensor([[0, LABEL_IGNORE_INDEX, 4], [3, 2, LABEL_IGNORE_INDEX]])
    multiplier, cap = 0.19611613513818404, 1.75
    transform = HeadTransform(logit_scale=multiplier, softcap=cap)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = torch.tanh(head(hidden) * multiplier / cap) * cap
        stock_loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="sum") / 13
        loss, correct, entropy, count = frozen_head_loss(hidden, head, transform, targets, 13, chunk_rows=3)
    torch.testing.assert_close(loss, stock_loss)
    (expected_grad,) = torch.autograd.grad(stock_loss, hidden)
    (actual_grad,) = torch.autograd.grad(loss, hidden)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    mask = targets != LABEL_IGNORE_INDEX
    torch.testing.assert_close(entropy, entropy_from_logits(logits.detach().float()[mask]).sum())
    assert count.item() == 4
    assert correct.item() == 2


@pytest.mark.parametrize("denominator", [None, 0, 9])
def test_all_ignored_matches_hf_loss_and_has_zero_hidden_gradient(denominator):
    head = nn.Linear(3, 5, bias=False).requires_grad_(False)
    hidden = torch.zeros(2, 3, 3, requires_grad=True)
    targets = torch.full(hidden.shape[:2], LABEL_IGNORE_INDEX)
    loss, correct, entropy, count = frozen_head_loss(hidden, head, HeadTransform(), targets, denominator)

    if denominator:
        assert loss.item() == 0
    else:
        assert loss.isnan()
    assert correct.item() == entropy.item() == count.item() == 0
    (grad,) = torch.autograd.grad(loss, hidden, grad_outputs=loss.new_tensor(2.5))
    torch.testing.assert_close(grad, torch.zeros_like(hidden))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
