"""Frozen-head CUDA score parity at the Muse Glimmer vocabulary width."""

import torch
import torch.nn.functional as F
from torch import nn

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.frozen_head_loss import frozen_head_loss, warm_frozen_head_loss
from halo.models.head_transform import HeadTransform
from tests.common.numerics import fro_rel_err


def test_frozen_head_score_matches_stock() -> None:
    vocab = 202_048  # More than one score block, with a partially filled last block.
    generator = torch.Generator(device="cuda").manual_seed(18)
    head = nn.Linear(32, vocab, bias=False, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    head.weight.normal_(std=0.2, generator=generator)
    # The softcap saturates both values; the first token wins the exact rounded tie.
    head.weight[4096, 0] = 60
    head.weight[8192, 0] = 90
    hidden = torch.randn((2, 4, 32), generator=generator, device="cuda")
    hidden[0, :2].zero_()
    hidden[0, :2, 0] = 1
    hidden.requires_grad_(True)
    targets = torch.tensor(
        [[4096, 8192, 7041, LABEL_IGNORE_INDEX], [vocab - 1, LABEL_IGNORE_INDEX, 1001, LABEL_IGNORE_INDEX]],
        device="cuda",
    )
    denominator = torch.tensor(19, device="cuda")
    transform = HeadTransform(logit_scale=0.19611613513818404, softcap=1.75)
    warm_frozen_head_loss(head.weight)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = transform.project(head, hidden).float()
        expected = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum") / denominator
        loss, correct, entropy, count = frozen_head_loss(hidden, head, transform, targets, denominator, chunk_rows=3)
        no_grad = frozen_head_loss(hidden.detach(), head, transform, targets, denominator, chunk_rows=3)

    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)
    mask = targets != LABEL_IGNORE_INDEX
    expected_matches = logits.detach().argmax(dim=-1)[mask] == targets[mask]
    assert expected_matches[:2].tolist() == [True, False]
    torch.testing.assert_close(correct, expected_matches.sum())
    log_probs = logits.detach()[mask].log_softmax(dim=-1)
    torch.testing.assert_close(entropy, -(log_probs.exp() * log_probs).sum())
    assert count.item() == 5
    assert not any(result.requires_grad for result in (correct, entropy, count, *no_grad))
    for actual, detached in zip((loss.detach(), correct, entropy, count), no_grad, strict=True):
        torch.testing.assert_close(actual, detached)

    seed = loss.new_tensor(-1.7)
    # The chunked loss stores the normalized hidden gradient and applies the outer seed in backward.
    (expected_grad,) = torch.autograd.grad(expected, hidden)
    expected_grad = expected_grad * seed
    (actual_grad,) = torch.autograd.grad(loss, hidden, grad_outputs=seed)
    assert fro_rel_err(actual_grad, expected_grad) < 1e-3
    assert not actual_grad[~mask].count_nonzero().item()
    assert head.weight.grad is None


if __name__ == "__main__":
    test_frozen_head_score_matches_stock()
