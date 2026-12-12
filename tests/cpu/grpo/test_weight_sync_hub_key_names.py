#!/usr/bin/env python
"""The vLLM weight sync must forward the hub key spelling, as a gathered checkpoint does. vLLM silently skips an
unknown name, so a renamed family (Laguna) would lose those tensors from every sync with no error."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.laguna import EPLagunaMoELayer
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.moe.family_specs import MoEFamilySpec
from halo.trainers.grpo.rollout.weight_push import gather_and_send_weights
from halo.weight_sync.chunking import snapshot_to_sync_device
from tests.common.ep_stubs import ReadyGatherMixin, bare_ep_layer
from tests.common.weight_sync import gathering_on_the_host

LAYER_PATH = "mlp"
NUM_EXPERTS, HIDDEN, INTERMEDIATE = 2, 6, 4


class _LagunaEPLayerStub(ReadyGatherMixin, EPMoELayerBase):
    """A gatherable stand-in for the EP-wrapped Laguna block, built on the base (``EPLagunaMoELayer.__init__`` needs
    live EP process groups). ``gather_expert_state_dict`` ignores the device, since this test asserts key spelling."""

    FAMILY = MoEFamilySpec(model_types=(), export_key_renames=EPLagunaMoELayer.FAMILY.export_key_renames)

    def __init__(self):
        nn.Module.__init__(self)
        self._expert_lora_attrs = frozenset()
        self.gate_up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN, 2 * INTERMEDIATE))
        self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, INTERMEDIATE, HIDDEN))
        self.gate = nn.Linear(HIDDEN, NUM_EXPERTS, bias=False)
        self.gate.e_score_correction_bias = nn.Parameter(torch.randn(NUM_EXPERTS), requires_grad=False)
        self.shared_experts = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, hidden_states, **kwargs):  # pragma: no cover - never called
        return hidden_states

    def expert_named_params(self):
        return [("gate_up_proj", self.gate_up_proj), ("down_proj", self.down_proj)]

    def gather_expert_state_dict(self, device: str = "cpu", merge_lora: bool = False, retain: bool = True) -> dict:
        if not retain:
            return {}
        return {
            "experts.gate_up_proj": self.gate_up_proj.detach(),
            "experts.down_proj": self.down_proj.detach(),
        }


class _PlainEPLayerStub(_LagunaEPLayerStub):
    """The same layer for a family whose hub and module spellings agree (every family but Laguna)."""

    FAMILY = MoEFamilySpec(model_types=())


class _Model(nn.Module):
    """One EP layer at ``mlp`` plus a dense param, so the non-EP names are exercised too."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.embed = nn.Embedding(4, HIDDEN)
        self.mlp = layer

    def forward(self, x):  # pragma: no cover - never called
        return x


class _RecordingSender:
    def __init__(self):
        self.sent: dict[str, torch.Tensor] = {}

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        assert name not in self.sent, f"{name} forwarded twice"
        self.sent[name] = weights

    def finish_weight_update(self) -> None:  # pragma: no cover - the caller flushes, not the gather
        pass


def _sync(layer: nn.Module) -> tuple[_RecordingSender, _Model]:
    model = _Model(layer)
    sender = _RecordingSender()
    gather_and_send_weights(model, sender)
    return sender, model


def test_sync_keys_equal_the_gathered_checkpoint_keys():
    layer = _LagunaEPLayerStub()
    sender, _model = _sync(layer)

    gathered = set(layer.gather_layer_state_dict(LAYER_PATH, retain=True))
    # The sync also forwards params outside the EP layer; no rename applies to those.
    assert set(sender.sent) == gathered | {"embed.weight"}, (
        f"sync keys drifted from the gather: only-sync={sorted(set(sender.sent) - gathered - {'embed.weight'})}, "
        f"only-gather={sorted(gathered - set(sender.sent))}"
    )


def test_renamed_modules_are_forwarded_under_the_hub_spelling():
    """vLLM drops these tensors under the module spelling."""
    sender, _model = _sync(_LagunaEPLayerStub())

    assert f"{LAYER_PATH}.experts.e_score_correction_bias" in sender.sent
    assert f"{LAYER_PATH}.shared_expert.weight" in sender.sent
    assert f"{LAYER_PATH}.gate.e_score_correction_bias" not in sender.sent
    assert f"{LAYER_PATH}.shared_experts.weight" not in sender.sent
    # A rename must not be a blanket rewrite: the router weight and the experts keep their names.
    assert f"{LAYER_PATH}.gate.weight" in sender.sent
    assert f"{LAYER_PATH}.experts.gate_up_proj" in sender.sent


def test_renaming_moves_the_key_not_the_payload():
    """A rewrite that shuffled payloads between keys would serve a router bias as a shared expert."""
    layer = _LagunaEPLayerStub()
    sender, _model = _sync(layer)

    assert torch.equal(
        sender.sent[f"{LAYER_PATH}.experts.e_score_correction_bias"], layer.gate.e_score_correction_bias
    )
    assert torch.equal(sender.sent[f"{LAYER_PATH}.shared_expert.weight"], layer.shared_experts.weight)
    assert torch.equal(sender.sent[f"{LAYER_PATH}.gate.weight"], layer.gate.weight)


def test_a_family_without_renames_is_untouched():
    layer = _PlainEPLayerStub()
    sender, _model = _sync(layer)

    assert set(sender.sent) == set(layer.gather_layer_state_dict(LAYER_PATH, retain=True)) | {"embed.weight"}
    assert f"{LAYER_PATH}.gate.e_score_correction_bias" in sender.sent
    assert f"{LAYER_PATH}.shared_experts.weight" in sender.sent


def test_dense_only_model_forwards_live_names():
    model = _Model(nn.Linear(HIDDEN, HIDDEN, bias=False))
    sender = _RecordingSender()
    gather_and_send_weights(model, sender)

    assert set(sender.sent) == {"embed.weight", f"{LAYER_PATH}.weight"}


@pytest.mark.parametrize("grouped", [False, True])
def test_ep1_snapshots_live_experts_but_reuses_a_fresh_interleave(grouped):
    gate = torch.ones(NUM_EXPERTS, HIDDEN, INTERMEDIATE)
    up = torch.full_like(gate, 2)
    interleaved = torch.stack((gate, up), dim=-1).flatten(-2)
    layer = bare_ep_layer(
        EPGptOssMoELayer,
        down_proj=torch.full((NUM_EXPERTS, INTERMEDIATE, HIDDEN), 3.0),
        **({"gate_proj_gmm": gate, "up_proj_gmm": up} if grouped else {"gate_up_proj": interleaved.clone()}),
    )
    layer.ep_config.process_group = None
    gate_name = f"{LAYER_PATH}.experts.gate_up_proj"
    down_name = f"{LAYER_PATH}.experts.down_proj"

    class _BufferingSender(_RecordingSender):
        def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
            snapshot = snapshot_to_sync_device(
                name, weights, device=None, buffered_bytes=0, budget=0, flush=self.finish_weight_update, owned=owned
            )
            if name == gate_name:
                assert (snapshot is weights) == grouped
            self.sent[name] = snapshot

    sender = _BufferingSender()
    with gathering_on_the_host():
        gather_and_send_weights(_Model(layer), sender)

    with torch.no_grad():
        for _, param in layer.expert_named_params():
            param.zero_()
    assert torch.equal(sender.sent[gate_name], interleaved)
    assert torch.equal(sender.sent[down_name], torch.full_like(layer.down_proj, 3.0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
