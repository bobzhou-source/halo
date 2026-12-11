#!/usr/bin/env python
"""``WeightEmaCallback``: HF's final save holds the average of the stepped weights, a DTensor's average is written into
its own shard, and runs the average cannot cover are refused."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch.distributed.tensor import Shard, distribute_tensor
from transformers import Trainer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from halo.callbacks.weight_ema import WeightEmaCallback
from halo.runtime.dtensor import to_local
from tests.common.distributed import fake_process_group_mesh

# Below the ramp's (1 + n) / (10 + n) for n >= 3 only, so both sides of the min are exercised.
_DECAY = 0.3
_STEPS = 6


def _averaged(initial: torch.Tensor, stepped: list[torch.Tensor]) -> torch.Tensor:
    average = initial.double()
    for n, value in enumerate(stepped, start=1):
        decay = min(_DECAY, (1 + n) / (10 + n))
        average = decay * average + (1 - decay) * value.double()
    return average


class _Regression(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 1)

    def forward(self, x, labels):
        return {"loss": torch.nn.functional.mse_loss(self.linear(x).squeeze(-1), labels)}


class _RecordStepped(TrainerCallback):
    """The weights right after each optimizer step, before any ``on_step_end`` runs."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.stepped: list[dict[str, torch.Tensor]] = []

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.stepped.append({name: p.detach().clone() for name, p in self.model.named_parameters()})


def test_the_final_save_holds_the_average(tmp_path):
    torch.manual_seed(0)
    model = _Regression()
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    rows = [{"x": torch.randn(4), "labels": torch.randn(())} for _ in range(4 * _STEPS)]
    recorder = _RecordStepped(model)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=_STEPS,
        per_device_train_batch_size=4,
        learning_rate=0.1,
        lr_scheduler_type="constant",
        save_strategy="steps",
        save_steps=10 * _STEPS,
        logging_strategy="no",
        report_to="none",
        use_cpu=True,
        disable_tqdm=True,
    )
    Trainer(model=model, args=args, train_dataset=rows, callbacks=[recorder, WeightEmaCallback(_DECAY)]).train()

    saved = load_file(tmp_path / f"checkpoint-{_STEPS}" / "model.safetensors")
    assert len(recorder.stepped) == _STEPS
    for name, start in initial.items():
        expected = _averaged(start, [step[name] for step in recorder.stepped]).float()
        torch.testing.assert_close(saved[name], expected, rtol=0, atol=1e-6)
        assert not torch.allclose(saved[name], recorder.stepped[-1][name], atol=1e-4)


def test_a_dtensor_shard_takes_its_own_average():
    """The average is per rank: rank 1 of 2 averages and writes only the rows it holds, in the parameter's dtype."""
    with fake_process_group_mesh(rank=1, world_size=2) as mesh:
        full = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        param = torch.nn.Parameter(distribute_tensor(full.to(torch.bfloat16), mesh, [Shard(0)], src_data_rank=None))
        callback = WeightEmaCallback(_DECAY)
        state = TrainerState(global_step=0, max_steps=2)
        callback.on_train_begin(
            SimpleNamespace(load_best_model_at_end=False),
            state,
            TrainerControl(),
            optimizer=SimpleNamespace(param_groups=[{"params": [param]}]),
        )
        shard = to_local(param)
        start = shard.clone()
        stepped = []
        with torch.no_grad():
            for step in (1, 2):
                shard.add_(4.0)
                stepped.append(shard.clone())
                state.global_step = step
                callback.on_step_end(None, state, TrainerControl())

        assert torch.equal(start, full[2:].to(torch.bfloat16))
        torch.testing.assert_close(to_local(param), _averaged(start, stepped).to(torch.bfloat16), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("global_step", "load_best_model_at_end", "match"),
    [(3, False, "cannot resume"), (0, True, "load_best_model_at_end")],
)
def test_a_run_the_average_cannot_cover_is_refused(global_step, load_best_model_at_end, match):
    with pytest.raises(ValueError, match=match):
        WeightEmaCallback(_DECAY).on_train_begin(
            SimpleNamespace(load_best_model_at_end=load_best_model_at_end),
            TrainerState(global_step=global_step, max_steps=10),
            TrainerControl(),
            optimizer=SimpleNamespace(param_groups=[]),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
