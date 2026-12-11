"""Slow-fast Polyak averaging: an fp32 shadow of every trainable parameter, moved toward the trained weights after each
optimizer step, kept per rank in each checkpoint and swapped into the model at train end."""

import logging
import os
from functools import partial

import torch
from safetensors import safe_open
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from halo.checkpoint.atomic import save_safetensors_file, staged_file
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.runtime.consensus import DeferredRankFailure
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import get_global_rank, get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

POLYAK_EMA_DIR = "polyak_ema"
_STEP_KEY = "global_step"


def polyak_ema_state_path(checkpoint_dir: str, rank: int, world_size: int) -> str:
    """Where ``rank`` of a ``world_size``-rank run keeps its shadow in ``checkpoint_dir``."""
    return os.path.join(checkpoint_dir, POLYAK_EMA_DIR, f"rank-{rank:05d}-of-{world_size:05d}.safetensors")


def _step_checkpoint(args, state) -> str:
    return os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")


def _resumed_checkpoint(args, state) -> str:
    """The checkpoint the trainer resumed from: an explicit directory, else ``true``'s newest complete one, which is
    the step directory of the restored ``global_step``."""
    resume = args.resume_from_checkpoint
    return resume if isinstance(resume, str) and os.path.isdir(resume) else _step_checkpoint(args, state)


def _fp32_copy(tensor: torch.Tensor) -> torch.Tensor:
    return torch.empty(tensor.shape, dtype=torch.float32, device=tensor.device).copy_(tensor)


def _write_state(path: str, shadows: dict[str, torch.Tensor], step: int) -> None:
    directory, filename = os.path.split(path)
    os.makedirs(directory, exist_ok=True)
    with staged_file(directory, filename) as staged:
        save_safetensors_file(shadows, staged, metadata={_STEP_KEY: str(step)})


def _read_state(path: str, step: int, params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The shadow saved at ``path``; raises unless it is ``step``'s and holds this rank's tensor of every parameter."""
    if not os.path.isfile(path):
        directory = os.path.dirname(path)
        found = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
        raise FileNotFoundError(
            f"polyak_ema_decay is set, but {path} does not exist (found {found or 'no Polyak EMA state'}). The "
            "checkpoint was saved without polyak_ema_decay or by another world size: resume it with the settings it "
            "was saved with, or start a fresh run."
        )
    with safe_open(path, framework="pt") as handle:
        saved_step = int((handle.metadata() or {}).get(_STEP_KEY, -1))
        if saved_step != step:
            raise ValueError(
                f"{path} holds the Polyak EMA of step {saved_step}, but the resumed state is at step {step}."
            )
        names = set(handle.keys())
        if names != set(params):
            raise ValueError(
                f"{path} averages other parameters than this run trains: missing {sorted(set(params) - names)[:5]}, "
                f"unexpected {sorted(names - set(params))[:5]}."
            )
        shadows = {}
        for name, param in params.items():
            local = to_local(param)
            saved = handle.get_tensor(name)
            if saved.shape != local.shape:
                raise ValueError(
                    f"{path} holds {name} at shape {tuple(saved.shape)}, but this rank's tensor of it is "
                    f"{tuple(local.shape)}: resume with the parallel layout the checkpoint was saved with."
                )
            shadows[name] = saved.to(device=local.device, dtype=torch.float32)
    return shadows


class PolyakEMACallback(TrainerCallback):
    """``shadow ← decay·shadow + (1 − decay)·θ`` after every optimizer step, on this rank's local tensor of each
    trainable parameter: an FSDP2 or TP shard, an FSDP-ignored expert tensor, a LoRA or full fine-tuning weight alike,
    so the update and the final swap run no collective. Only a save or resume agrees on failure across ranks; the state
    is per rank, so a resume needs the world size and layout it was saved with."""

    def __init__(self, decay: float):
        self.decay = decay
        self._params: dict[str, torch.Tensor] = {}
        self._shadows: dict[str, torch.Tensor] = {}
        self._saved_step: int | None = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        """COLLECTIVE on a resume, which loads the shadow its checkpoint holds."""
        # The sharded parameters the optimizer steps, not the transient unsharded ones a forward before training
        # (the reference sweep) can leave registered.
        reshard_fsdp2_modules(model)
        self._params = {name: param for name, param in model.named_parameters() if param.requires_grad}
        if not self._params:
            raise ValueError("polyak_ema_decay is set, but the model has no trainable parameter to average.")
        self._saved_step = None
        if state.global_step == 0:
            with torch.no_grad():
                self._shadows = {name: _fp32_copy(to_local(param)) for name, param in self._params.items()}
            return
        path = polyak_ema_state_path(_resumed_checkpoint(args, state), get_global_rank(), get_global_world_size())
        guard = DeferredRankFailure("Polyak EMA resume")
        shadows = guard.run(partial(_read_state, path, state.global_step, self._params))
        guard.store_reject("polyak_ema/restore")
        self._shadows = shadows

    @torch.no_grad()
    def on_optimizer_step(self, args, state, control, **kwargs):
        weight = 1.0 - self.decay
        fp32_shadows, fp32_locals = [], []
        for name, param in self._params.items():
            # Read per step: FSDP2's lazy init may replace a shard's local tensor after train begin.
            local, shadow = to_local(param), self._shadows[name]
            if local.dtype == torch.float32:
                fp32_shadows.append(shadow)
                fp32_locals.append(local)
            else:
                # One upcast at a time bounds the transient to the largest tensor.
                shadow.lerp_(local.float(), weight)
        if fp32_shadows:
            torch._foreach_lerp_(fp32_shadows, fp32_locals, weight)

    def on_step_end(self, args, state, control, **kwargs):
        # After DefaultFlowCallback has armed the step's save: written before the trainer's, so a crash between the two
        # leaves a checkpoint without trainer_state.json, which a resume passes over.
        if control.should_save:
            self._save(args, state)

    def on_epoch_end(self, args, state, control, **kwargs):
        if control.should_save:
            self._save(args, state)

    def on_save(self, args, state, control, **kwargs):
        # A save no step hook foresaw (``save_strategy: best`` decides after evaluating).
        if self._saved_step != state.global_step:
            self._save(args, state)

    @torch.no_grad()
    def on_train_end(self, args, state, control, model=None, **kwargs):
        reshard_fsdp2_modules(model)
        for name, param in self._params.items():
            to_local(param).copy_(self._shadows[name])
        self._shadows = {}
        if is_global_main_process():
            logger.info(f"✓ Polyak EMA weights (decay {self.decay}) swapped in at step {state.global_step}")

    def _save(self, args, state) -> None:
        """COLLECTIVE: a write failing on any rank raises on every rank."""
        checkpoint = _step_checkpoint(args, state)
        path = polyak_ema_state_path(checkpoint, get_global_rank(), get_global_world_size())
        guard = DeferredRankFailure(f"Polyak EMA state write to {checkpoint}")
        guard.run(partial(_write_state, path, self._shadows, state.global_step))
        guard.store_reject("polyak_ema/save")
        self._saved_step = state.global_step
