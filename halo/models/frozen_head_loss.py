"""Token-chunked causal loss and metrics for a frozen output head."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn
from torch.autograd.function import once_differentiable

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.models.head_transform import HeadTransform


@triton.jit(do_not_specialize=["rows"])
def _score_rows(
    Logits,
    Targets,
    TargetLogits,
    Scores,
    Correct,
    DLogits,
    LossSeed,
    rows,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
    NEEDS_GRAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    logits = Logits + row * VOCAB
    target = tl.load(Targets + row)
    target_logit = tl.load(TargetLogits + row).to(tl.float32)

    # Keep the entropy moment centered at the running maximum, even for nearly one-hot rows.
    maximum = target_logit
    mass = 0.0
    moment = 0.0
    beaten = tl.full((BLOCK,), False, tl.int1)
    lane = tl.arange(0, BLOCK)
    for start in range(0, VOCAB, BLOCK):
        column = start + lane
        valid = column < VOCAB
        z = tl.load(logits + column, valid, other=float("-inf")).to(tl.float32)
        # PyTorch argmax selects the first maximum (or the first NaN).
        ahead = (z > target_logit) | ((z == target_logit) & (column < target))
        ahead = tl.where(target_logit != target_logit, (z != z) & (column < target), ahead | (z != z))
        beaten |= valid & ahead

        new_max = tl.maximum(maximum, tl.max(z))
        shift = maximum - new_max
        rescale = tl.exp(shift)
        prev_mass = mass * rescale
        delta = z - new_max
        weights = tl.exp(delta)
        mass = prev_mass + tl.sum(weights)
        moment = moment * rescale + prev_mass * shift + tl.sum(tl.where(valid, weights * delta, 0.0))
        maximum = new_max

    log_mass = tl.log(mass)
    tl.store(Scores + row, log_mass - (target_logit - maximum))
    tl.store(Scores + rows + row, log_mass - moment / mass)
    tl.store(Correct + row, tl.sum(beaten.to(tl.int32)) == 0)

    if NEEDS_GRAD:
        seed = tl.load(LossSeed).to(tl.float32)
        for start in range(0, VOCAB, BLOCK):
            column = start + lane
            valid = column < VOCAB
            z = tl.load(logits + column, valid, other=0).to(tl.float32)
            p = tl.exp((z - maximum) - log_mass)
            grad = tl.fma(seed, p, tl.where(column == target, -seed, 0.0))
            tl.store(DLogits + row * VOCAB + column, grad, valid)


@torch.no_grad()
def _score_cuda(logits, targets, denominator, needs_grad):
    # Gather preserves PyTorch's bounds check without loading or copying the vocabulary plane.
    target_logits = logits.gather(1, targets[:, None])
    rows, vocab = logits.shape
    scores = logits.new_empty((2, rows), dtype=torch.float32)
    correct = logits.new_empty(rows, dtype=torch.bool)
    grad = torch.empty_like(logits) if needs_grad else None
    seed = logits.new_ones((), dtype=torch.float32) / denominator if needs_grad else None
    block = min(4096, triton.next_power_of_2(vocab))
    _score_rows[(rows,)](logits, targets, target_logits, scores, correct, grad, seed, rows, vocab, block, needs_grad)
    loss_sum, entropy = scores.sum(dim=1).unbind()
    return loss_sum, correct.sum(), entropy, grad


def warm_frozen_head_loss(weight: torch.Tensor) -> None:
    """Compile both CUDA score variants for this head's vocabulary, without projecting through its weights."""
    if not weight.is_cuda or not weight.shape[0]:
        return
    with torch.cuda.device(weight.device):
        logits = weight.new_zeros((1, weight.shape[0]))
        targets = logits.new_zeros((1,), dtype=torch.long)
        for needs_grad in (False, True):
            _score_cuda(logits, targets, 1, needs_grad)


def _score_chunk(hidden, head, transform, targets, denominator, needs_grad):
    with torch.set_grad_enabled(needs_grad):
        hidden.requires_grad_(needs_grad)
        # Keep all projection and softcap casts, including those in their backward, in the model's dtype.
        logits = transform.project(head, hidden)
    if (
        type(logits) is torch.Tensor
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.is_contiguous()
        and logits.shape[-1] > 0
        and type(targets) is torch.Tensor
        and targets.dtype == torch.long
        and (
            not isinstance(denominator, torch.Tensor) or (type(denominator) is torch.Tensor and denominator.ndim == 0)
        )
    ):
        loss_sum, correct, entropy, d_logits = _score_cuda(logits, targets, denominator, needs_grad)
        grad = None
        if d_logits is not None:
            with torch.autocast(hidden.device.type, enabled=False):
                (grad,) = torch.autograd.grad(logits, hidden, grad_outputs=d_logits)
        return loss_sum, correct, entropy, grad

    with torch.set_grad_enabled(needs_grad):
        logits = logits.float()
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
