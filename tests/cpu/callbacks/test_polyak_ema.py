#!/usr/bin/env python
"""PolyakEMACallback: the swapped-in weights against a hand-computed Polyak average, the fp32 shadow of a bf16 weight,
the checkpoint round trip and the resumes it refuses, the same on FSDP2 shards over two gloo ranks, and
the SFT and offline GRPO config gates."""

import datetime
import os
import shutil
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers import TrainerControl, TrainerState
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.polyak_ema import PolyakEMACallback, polyak_ema_state_path
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.configs.parser import HaloArgumentParser
from halo.configs.sft import HaloSFTConfig, SFTScriptArguments
from halo.runtime.dtensor import to_local
from tests.common.gloo import run_gloo_ranks
from tests.common.parallelism import make_parallelism_config

DECAY = 0.75
STEPS = 3
WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=120)


def _model(dtype: torch.dtype = torch.float32, hidden: int = 6) -> torch.nn.Sequential:
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, hidden), torch.nn.Linear(hidden, 2)).to(dtype)
    model[1].bias.requires_grad_(False)
    return model


def _trainable(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return {name: param for name, param in model.named_parameters() if param.requires_grad}


def _batch(step: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(5, 4, generator=torch.Generator().manual_seed(step)).to(dtype)


def _optimizer_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int) -> None:
    dtype = next(model.parameters()).dtype
    model(_batch(step, dtype)).float().square().mean().backward()
    optimizer.step()
    optimizer.zero_grad()


def _run(output_dir, resume=None) -> SimpleNamespace:
    return SimpleNamespace(output_dir=str(output_dir), resume_from_checkpoint=resume)


def _checkpoint(output_dir, step: int) -> str:
    return os.path.join(str(output_dir), f"{PREFIX_CHECKPOINT_DIR}-{step}")


def _train(model, callback, args, state, *, steps: int = STEPS, start: int = 0) -> dict[str, torch.Tensor]:
    """Train ``steps`` SGD steps under ``callback``; returns the float64 Polyak average of the trainable weights from
    the values they start at."""
    control = TrainerControl()
    expected = {name: to_local(param).detach().double().clone() for name, param in _trainable(model).items()}
    optimizer = torch.optim.SGD(_trainable(model).values(), lr=0.5)
    for step in range(start + 1, start + steps + 1):
        _optimizer_step(model, optimizer, step)
        callback.on_optimizer_step(args, state, control)
        state.global_step = step
        for name, param in _trainable(model).items():
            expected[name] = DECAY * expected[name] + (1 - DECAY) * to_local(param).detach().double()
    return expected


def _fresh(model, output_dir) -> tuple[PolyakEMACallback, SimpleNamespace, TrainerState]:
    callback, args, state = PolyakEMACallback(DECAY), _run(output_dir), TrainerState()
    callback.on_train_begin(args, state, TrainerControl(), model=model)
    return callback, args, state


def _save_at_step_end(callback, args, state) -> None:
    control = TrainerControl()
    control.should_save = True
    callback.on_step_end(args, state, control)


def _resume(model, args, step: int) -> PolyakEMACallback:
    callback = PolyakEMACallback(DECAY)
    callback.on_train_begin(args, TrainerState(global_step=step), TrainerControl(), model=model)
    return callback


def test_the_swapped_in_weights_are_the_hand_computed_polyak_average(tmp_path):
    model = _model()
    frozen = model[1].bias.detach().clone()
    callback, args, state = _fresh(model, tmp_path)
    expected = _train(model, callback, args, state)
    fast = {name: param.detach().double().clone() for name, param in _trainable(model).items()}

    callback.on_train_end(args, state, TrainerControl(), model=model)

    for name, param in _trainable(model).items():
        assert not torch.allclose(fast[name], expected[name]), f"premise: {name}'s average differs from its weight"
        torch.testing.assert_close(param.detach().double(), expected[name], rtol=1e-5, atol=1e-6)
    assert torch.equal(model[1].bias, frozen), "a frozen parameter was averaged"


def test_a_bf16_weight_is_averaged_in_an_fp32_shadow(tmp_path):
    model = _model(torch.bfloat16)
    callback, args, state = _fresh(model, tmp_path)
    expected = _train(model, callback, args, state)
    _save_at_step_end(callback, args, state)

    path = polyak_ema_state_path(_checkpoint(tmp_path, STEPS), 0, 1)
    with safe_open(path, framework="pt") as handle:
        assert handle.metadata() == {"global_step": str(STEPS)}
    saved = load_file(path)
    assert saved.keys() == expected.keys()
    for name, shadow in saved.items():
        assert shadow.dtype == torch.float32
        torch.testing.assert_close(shadow.double(), expected[name], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("explicit_path", [False, True])
def test_a_resumed_run_ends_on_the_uninterrupted_runs_average(tmp_path, explicit_path):
    model, twin = _model(), _model()
    callback, args, state = _fresh(model, tmp_path)
    _train(model, callback, args, state)
    _save_at_step_end(callback, args, state)
    twin.load_state_dict(model.state_dict())
    _train(model, callback, args, state, steps=2, start=STEPS)
    callback.on_train_end(args, state, TrainerControl(), model=model)

    if explicit_path:
        resume_args = _run(tmp_path / "elsewhere", resume=_checkpoint(tmp_path, STEPS))
    else:
        resume_args = _run(tmp_path, resume=True)
    resumed = _resume(twin, resume_args, STEPS)
    resumed_state = TrainerState(global_step=STEPS)
    _train(twin, resumed, resume_args, resumed_state, steps=2, start=STEPS)
    resumed.on_train_end(resume_args, resumed_state, TrainerControl(), model=twin)

    for name, param in _trainable(twin).items():
        torch.testing.assert_close(param, _trainable(model)[name], rtol=0, atol=0)


def _saved_run(tmp_path) -> SimpleNamespace:
    model = _model()
    callback, args, state = _fresh(model, tmp_path)
    _train(model, callback, args, state)
    _save_at_step_end(callback, args, state)
    return args


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("missing", "does not exist"),
        ("other_step", f"holds the Polyak EMA of step {STEPS}, but the resumed state is at step {STEPS + 1}"),
        ("other_parameters", "averages other parameters than this run trains"),
        ("other_shape", r"at shape \(6, 4\), but this rank's tensor of it is \(8, 4\)"),
    ],
)
def test_a_resume_refuses_a_shadow_it_cannot_use(tmp_path, case, match):
    args = _saved_run(tmp_path)
    model, step = _model(), STEPS
    if case == "missing":
        shutil.rmtree(os.path.join(_checkpoint(tmp_path, STEPS), "polyak_ema"))
    elif case == "other_step":
        step = STEPS + 1
        shutil.move(_checkpoint(tmp_path, STEPS), _checkpoint(tmp_path, step))
    elif case == "other_parameters":
        model[1].bias.requires_grad_(True)
    else:
        model = _model(hidden=8)
    with pytest.raises(RuntimeError, match=match):
        _resume(model, args, step)


def test_a_save_no_step_hook_foresaw_is_written_on_save(tmp_path):
    model = _model()
    callback, args, state = _fresh(model, tmp_path)
    _train(model, callback, args, state)
    path = polyak_ema_state_path(_checkpoint(tmp_path, STEPS), 0, 1)
    callback.on_step_end(args, state, TrainerControl())
    assert not os.path.exists(path)

    callback.on_save(args, state, TrainerControl())

    with safe_open(path, framework="pt") as handle:
        assert handle.metadata() == {"global_step": str(STEPS)}


def test_a_model_with_nothing_trainable_is_refused(tmp_path):
    model = _model().requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable parameter"):
        _fresh(model, tmp_path)


def _sharded_model() -> torch.nn.Sequential:
    model = _model()
    mesh = init_device_mesh("cpu", (WORLD,))
    for layer in model:
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _fsdp2_worker(rank: int, output_dir: str) -> None:
    reference = _model()
    sharded = _sharded_model()
    assert all(isinstance(param, DTensor) for param in _trainable(sharded).values()), "premise: sharded parameters"
    callback, args, state = _fresh(sharded, output_dir)

    expected = {name: param.detach().double().clone() for name, param in _trainable(reference).items()}
    reference_optimizer = torch.optim.SGD(_trainable(reference).values(), lr=0.5)
    optimizer = torch.optim.SGD(_trainable(sharded).values(), lr=0.5)
    for step in range(1, STEPS + 1):
        _optimizer_step(reference, reference_optimizer, step)
        _optimizer_step(sharded, optimizer, step)
        callback.on_optimizer_step(args, state, TrainerControl())
        state.global_step = step
        for name, param in _trainable(reference).items():
            expected[name] = DECAY * expected[name] + (1 - DECAY) * param.detach().double()
    _save_at_step_end(callback, args, state)

    saved = load_file(polyak_ema_state_path(_checkpoint(output_dir, STEPS), rank, WORLD))
    saved_shapes = {name: tuple(tensor.shape) for name, tensor in saved.items()}
    local_shapes = {name: tuple(to_local(param).shape) for name, param in _trainable(sharded).items()}
    assert saved_shapes == local_shapes
    assert saved_shapes["0.weight"] == (3, 4), "the shadow is not this rank's shard"

    resumed = _resume(sharded, args, STEPS)
    resumed.on_train_end(args, state, TrainerControl(), model=sharded)
    for name, param in _trainable(sharded).items():
        torch.testing.assert_close(param.full_tensor().double(), expected[name], rtol=1e-5, atol=1e-6)


def test_fsdp2_shards_average_save_and_resume_on_their_own_rank(tmp_path):
    run_gloo_ranks(_fsdp2_worker, WORLD, str(tmp_path), pg_timeout=PG_TIMEOUT)


_CPU_OK = {"output_dir": "/tmp/test_output", "bf16": False}


@pytest.mark.parametrize("config_cls", [HaloSFTConfig, OfflineGRPOConfig])
@pytest.mark.parametrize("decay", [0.0, 1.0, -0.5, 1.5, float("nan"), float("inf"), True, "0.995"])
def test_config_refuses_an_invalid_decay(config_cls, decay):
    with pytest.raises(ValueError, match="polyak_ema_decay"):
        config_cls(polyak_ema_decay=decay, **_CPU_OK)


def test_offline_grpo_polyak_ema_is_off_by_default_and_takes_a_decay():
    assert OfflineGRPOConfig(**_CPU_OK).polyak_ema_decay is None
    assert OfflineGRPOConfig(polyak_ema_decay=0.99, **_CPU_OK).polyak_ema_decay == 0.99


@pytest.mark.parametrize("config_cls", [HaloSFTConfig, OfflineGRPOConfig])
def test_config_refuses_polyak_ema_beside_load_best_model_at_end(config_cls):
    with pytest.raises(ValueError, match="would replace the best checkpoint load_best_model_at_end loads"):
        config_cls(polyak_ema_decay=0.99, load_best_model_at_end=True, **_CPU_OK)


def test_sft_yaml_decay_sets_the_average_swapped_into_the_model(tmp_path):
    yaml_path = tmp_path / "sft.yaml"
    yaml_path.write_text(
        "polyak_ema_decay: 0.995\nbf16: false\nuse_cpu: true\nreport_to: none\nenable_efficiency_metrics: false\n"
        f"output_dir: {tmp_path / 'run'}\n"
    )
    parser = HaloArgumentParser((SFTScriptArguments, HaloSFTConfig))
    args, config = parser.parse_dict(parser.load_values([str(yaml_path)]))
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    callbacks = build_run_callbacks(
        args, config, model, make_parallelism_config(world_size=1, gpus_per_node=1), balancing_mode="none"
    )
    (ema,) = [callback for callback in callbacks if isinstance(callback, PolyakEMACallback)]
    state, control = TrainerState(), TrainerControl()
    ema.on_train_begin(config, state, control, model=model)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema.on_optimizer_step(config, state, control)
    state.global_step = 1
    ema.on_train_end(config, state, control, model=model)
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, 0.005))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
