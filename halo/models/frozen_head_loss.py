"""Token-chunked causal loss and metrics for a frozen output head."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.models.head_transform import HeadTransform


def _score_chunk(hidden, head, transform, targets, denominator, needs_grad):
    with torch.set_grad_enabled(needs_grad):
        hidden.requires_grad_(needs_grad)
        logits = transform.project(head, hidden).float()
        correct = (logits.argmax(dim=-1) == targets).sum()
        log_probs = F.log_softmax(logits, dim=-1)
        del logits
        loss_sum = F.nll_loss(log_probs, targets, reduction="sum")
        # Normalize before backpropagating through the cast to the head's compute dtype.
        chunk_loss = loss_sum / denominator if needs_grad else None

    grad = None
    if chunk_loss is not None:
        with torch.autocast(hidden.device.type, enabled=False):
            (grad,) = torch.autograd.grad(chunk_loss, hidden)
    entropy = -log_probs.exp().mul_(log_probs).sum(dim=-1).sum()
    return loss_sum.detach(), correct, entropy, grad


class _FrozenHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, head, transform, targets, num_items_in_batch, chunk_rows):
        targets = targets.to(hidden.device)
        positions = (targets != LABEL_IGNORE_INDEX).nonzero(as_tuple=True)[0]
        count = positions.numel()
        denominator = count if num_items_in_batch is None else num_items_in_batch
        if isinstance(denominator, torch.Tensor):
            denominator = denominator.to(hidden.device)

        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        entropy_sum = torch.zeros_like(loss_sum)
        correct_count = hidden.new_zeros((), dtype=torch.long)
        d_hidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        for start in range(0, count, chunk_rows):
            rows = positions[start : start + chunk_rows]
            chunk_loss, chunk_correct, chunk_entropy, grad = _score_chunk(
                hidden.index_select(0, rows),
                head,
                transform,
                targets.index_select(0, rows),
                denominator,
                d_hidden is not None,
            )
            loss_sum.add_(chunk_loss)
            correct_count.add_(chunk_correct)
            entropy_sum.add_(chunk_entropy)
            if d_hidden is not None:
                d_hidden.index_copy_(0, rows, grad)

        if d_hidden is not None:
            ctx.save_for_backward(d_hidden)
        local_count = hidden.new_full((), count, dtype=torch.long)
        ctx.mark_non_differentiable(correct_count, entropy_sum, local_count)
        return loss_sum / denominator, correct_count, entropy_sum, local_count

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, _grad_correct, _grad_entropy, _grad_count):
        (d_hidden,) = ctx.saved_tensors
        return d_hidden * grad_loss, None, None, None, None, None


def frozen_head_loss(
    hidden: torch.Tensor,
    head: nn.Linear,
    transform: HeadTransform,
    targets: torch.Tensor,
    num_items_in_batch: int | torch.Tensor | None,
    *,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return loss, correct count, entropy sum and local count for already shifted ``[B, S]`` targets.

    Only the first-order gradient of ``hidden`` (``[B, S, H]``) is supported. With all targets ignored,
    the metrics and hidden gradient are zero; loss is NaN if the denominator is zero and zero otherwise.
    """
    if hidden.ndim != 3 or targets.shape != hidden.shape[:2]:
        raise ValueError("frozen_head_loss requires hidden [B, S, H] and aligned targets [B, S].")
    if any(parameter.requires_grad for parameter in head.parameters()):
        raise ValueError("frozen_head_loss requires a frozen output head.")
    if chunk_rows is None:
        chunk_rows = logit_chunk_rows(head.out_features)
    if chunk_rows <= 0:
        raise ValueError("frozen_head_loss requires chunk_rows > 0.")
    return _FrozenHeadLoss.apply(
        hidden.flatten(0, 1), head, transform, targets.flatten(), num_items_in_batch, chunk_rows
    )
