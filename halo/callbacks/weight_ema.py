"""An exponential moving average of the trained parameters, written over them before the run's final save."""

from __future__ import annotations

import logging

import torch
from transformers import TrainerCallback

from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class WeightEmaCallback(TrainerCallback):
    """Keep an fp32 average of every parameter the optimizer steps, updated after each step at
    ``min(decay, (1 + n) / (10 + n))`` for the ``n``-th update, and copy it over the parameters at ``max_steps``, after
    the last update and before HF's final save reads them. Each rank averages its own shard: no collective. Saves
    before the last step carry the stepped parameters, and the average is never checkpointed, so resume is refused."""

    def __init__(self, decay: float) -> None:
        self.decay = decay
        self._averages: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        self._updates = 0
        self._written = False

    def on_train_begin(self, args, state, control, optimizer, **kwargs):
        if state.global_step > 0:
            raise ValueError(
                f"weight_ema_decay cannot resume at step {state.global_step}: checkpoints do not hold the average. "
                "Start a fresh run, or drop weight_ema_decay."
            )
        if args.load_best_model_at_end:
            raise ValueError(
                "weight_ema_decay with load_best_model_at_end would replace the averaged weights with a checkpoint "
                "that holds the stepped ones. Drop one of the two."
            )
        # The parameter, not its local tensor: FSDP2 may rebind a DTensor's local tensor at its lazy init.
        params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
        with torch.no_grad():
            self._averages = [(p, to_local(p).detach().float().clone()) for p in params]

    def on_step_end(self, args, state, control, **kwargs):
        self._updates += 1
        decay = min(self.decay, (1 + self._updates) / (10 + self._updates))
        with torch.no_grad():
            for param, average in self._averages:
                average.mul_(decay).add_(to_local(param), alpha=1 - decay)
            if state.global_step >= state.max_steps:
                for param, average in self._averages:
                    to_local(param).copy_(average)
                self._written = True

    def on_train_end(self, args, state, control, **kwargs):
        if not self._written and is_global_main_process():
            logger.warning(
                f"Training stopped at step {state.global_step} of {state.max_steps}: weight_ema_decay wrote no "
                "average, so every checkpoint of this run holds the stepped weights."
            )
