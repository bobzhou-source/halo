#!/usr/bin/env python
"""Muse Glimmer's instance-scoped SFT head against the stock composite and loss metrics."""

import copy
import inspect

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading import frozen_head
from halo.model_loading.frozen_head import install_frozen_head_loss
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import _record_loss_metrics
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

_KNOB = "HALO_MUSE_GLIMMER_KERNELS"


@pytest.fixture
def cpu_head(monkeypatch):
    # Only the CUDA gate stands in: the model, LoRA, loss and metric updates are real.
    monkeypatch.setattr(frozen_head, "_supports_head_device", lambda weight: weight.device.type == "cpu")
    monkeypatch.setenv(_KNOB, "1")


def _tiny():
    torch.manual_seed(5)
    model = tiny_family_model(
        TINY_DENSE_FAMILIES["muse_glimmer"],
        overrides={
            "vocab_size": 64,
            "num_hidden_layers": 4,
            "output_multiplier": 0.23,
            "final_logit_softcapping": 0.5,
        },
    ).train()
    model.lm_head.requires_grad_(False)
    return model


def _batch():
    return {
        "input_ids": torch.tensor([[1, 4, 27, 3, 11], [1, 12, 5, 7, 0]]),
        "labels": torch.tensor([[1, 4, -100, 3, 11], [1, -100, 5, 7, -100]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1], [0, 1, 2, 3, 0]]),
        "use_cache": False,
    }


def _install(model, metrics):
    return install_frozen_head_loss(
        model, record_entropy=lambda total, count: metrics.fraction("entropy", total, count)
    )


@pytest.mark.parametrize("denominator", [None, torch.tensor(7)])
def test_peft_loss_gradients_and_metrics_match_stock(cpu_head, denominator):
    base = _tiny()
    # Saturate some vocabulary rows without making the whole projection's gradient vanish.
    with torch.no_grad():
        base.lm_head.weight[:4].mul_(1000)
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", target_modules=["q_proj", "down_proj"], r=2))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.02)
    stock = copy.deepcopy(model)
    inputs = _batch()
    inputs["input_ids"][0, 0] = base.config.image_token_id  # Text-only composite maps placeholders before embedding.
    if denominator is None:
        offsets = torch.tensor([0, 5, 9], dtype=torch.int32)
        inputs.update(cu_seq_lens_q=offsets, cu_seq_lens_k=offsets, max_length_q=5, max_length_k=5)
    labels = inputs["labels"]
    with torch.no_grad():
        preds = stock(**inputs).logits.argmax(dim=-1)
    labels[0, 1] = preds[0, 0]
    labels[0, 3] = (preds[0, 2] + 1) % base.config.text_config.vocab_size
    labels[0, 4] = preds[0, 3]
    labels[1, 0] = preds[0, 4]  # Never a supervised continuation of row 0.
    labels[1, 2] = (preds[1, 1] + 1) % base.config.text_config.vocab_size
    labels[1, 3] = preds[1, 2]

    ref_metrics, metrics = WorldMetrics(), WorldMetrics()
    ref = stock(**inputs, num_items_in_batch=denominator)
    _record_loss_metrics(ref_metrics, ref, inputs, labels, None, training=True)
    signature = inspect.signature(base.forward)
    assert _install(model, metrics)
    assert inspect.signature(base.forward) == signature
    actual = model(**inputs, num_items_in_batch=denominator)
    assert actual.logits is None
    assert actual["token_accuracy"].item() == pytest.approx(0.6)
    torch.testing.assert_close(actual["loss"], ref.loss)
    _record_loss_metrics(metrics, actual, inputs, labels, None, training=True)
    assert metrics.flush() == pytest.approx(ref_metrics.flush())

    # The upstream instance still projects logits, and installing does not change the saved tensors.
    assert stock(**inputs).logits.shape == (2, 5, base.config.text_config.vocab_size)
    torch.testing.assert_close(model.state_dict(), stock.state_dict(), atol=0, rtol=0)
    (actual.loss * 1.75).backward()
    (ref.loss * 1.75).backward()
    actual_grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    ref_grads = {name: p.grad for name, p in stock.named_parameters() if p.grad is not None}
    assert ref_grads and any(grad.abs().max().item() > 0 for grad in ref_grads.values())
    assert base.lm_head.weight.grad is None
    torch.testing.assert_close(actual_grads, ref_grads, atol=1e-7, rtol=4e-5)


def test_rejects_a_cpu_head_without_the_test_override(monkeypatch):
    monkeypatch.setenv(_KNOB, "1")
    assert not _install(_tiny(), WorldMetrics())


@pytest.mark.parametrize("case", ["knob-off", "multi-rank", "other-family", "trainable", "peft-head", "hooked"])
def test_install_guards(cpu_head, monkeypatch, case):
    model = _tiny()
    if case == "knob-off":
        monkeypatch.setenv(_KNOB, "0")
    elif case == "multi-rank":
        monkeypatch.setenv("WORLD_SIZE", "2")
    elif case == "other-family":
        model = nn.Sequential(model.lm_head)
    elif case == "trainable":
        model.lm_head.requires_grad_(True)
    elif case == "peft-head":
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", target_modules=["lm_head"], r=2))
    else:
        model.lm_head.register_forward_hook(lambda _layer, _inputs, logits: -logits)
    assert not _install(model, WorldMetrics())


@pytest.mark.parametrize(
    "case",
    [
        "eval",
        "no-grad",
        "unlabelled",
        "positional",
        "slice",
        "shift-labels",
        "ignore-index",
        "tuple",
        "media",
        "unfrozen",
        "knob-off",
    ],
)
def test_incompatible_calls_keep_stock_outputs(cpu_head, monkeypatch, case):
    model = _tiny()
    metrics = WorldMetrics()
    assert _install(model, metrics)
    stock = _tiny()
    inputs = _batch()
    args = ()
    if case == "eval":
        model.eval()
        stock.eval()
    elif case == "unlabelled":
        inputs.pop("labels")
    elif case == "positional":
        args = (inputs.pop("input_ids"),)
    elif case == "slice":
        inputs["logits_to_keep"] = torch.tensor([4, 3, 2, 1, 0])
    elif case == "shift-labels":
        inputs["shift_labels"] = inputs["labels"].roll(shifts=1, dims=1)
    elif case == "ignore-index":
        inputs["ignore_index"] = -5
        inputs["labels"] = inputs["labels"].masked_fill(inputs["labels"] == LABEL_IGNORE_INDEX, -5)
    elif case == "tuple":
        inputs["return_dict"] = False
    elif case == "media":
        inputs["input_ids"][0, 0] = model.config.image_token_id
        features = torch.ones(1, model.config.text_config.hidden_size)
        inputs["mm_encoder_outputs"] = {"image": BaseModelOutputWithPooling(pooler_output=(features,))}
    elif case == "unfrozen":
        model.lm_head.requires_grad_(True)
        stock.lm_head.requires_grad_(True)
    elif case == "knob-off":
        monkeypatch.setenv(_KNOB, "0")

    with torch.set_grad_enabled(case != "no-grad"):
        expected = stock(*args, **inputs)
        actual = model(*args, **inputs)
    if case == "tuple":
        assert isinstance(actual, tuple)
        torch.testing.assert_close(actual, expected)
    else:
        torch.testing.assert_close(actual.logits, expected.logits)
        torch.testing.assert_close(actual.loss, expected.loss)
    assert not metrics.flush()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
