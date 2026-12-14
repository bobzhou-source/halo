"""Instance-scoped frozen output head for Muse Glimmer text SFT."""

from collections.abc import Callable
from functools import wraps

import torch
from torch import nn
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerCausalLMOutputWithPast,
    MuseGlimmerForConditionalGeneration,
)

from halo.kernels.logprobs import shift_labels_left
from halo.models.families.muse_glimmer import uses_muse_glimmer_kernels
from halo.models.frozen_head_loss import frozen_head_loss, warm_frozen_head_loss
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import launcher_global_world_size

_TEXT_SFT_KEYS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "position_ids",
        # FlashAttention's sequence boundaries, passed through to the backbone.
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        "labels",
        "use_cache",
        "num_items_in_batch",
        # PEFT includes these even when the caller did not specify them.
        "inputs_embeds",
        "output_attentions",
        "output_hidden_states",
        "return_dict",
    }
)


def _supports_head_device(weight: torch.Tensor) -> bool:
    return weight.is_cuda and weight.dtype == torch.bfloat16


def _is_plain_frozen_head(head: nn.Module) -> bool:
    return (
        type(head) is nn.Linear
        and head.bias is None
        and type(head.weight) is nn.Parameter
        and not head.weight.requires_grad
        and not head._forward_hooks
        and not head._forward_pre_hooks
        and not head._backward_hooks
        and not head._backward_pre_hooks
        and "forward" not in vars(head)
    )


def install_frozen_head_loss(
    model: nn.Module, *, record_entropy: Callable[[torch.Tensor, torch.Tensor], None]
) -> bool:
    """On eligible single-GPU text SFT models, bind the loss-only path; return whether installed."""
    if not uses_muse_glimmer_kernels() or launcher_global_world_size() != 1:
        return False
    model = base_transformers_model(model)
    if type(model) is not MuseGlimmerForConditionalGeneration or "forward" in vars(model):
        return False
    head = model.lm_head
    if (
        not _is_plain_frozen_head(head)
        or not _supports_head_device(head.weight)
        or head.out_features != model.config.text_config.vocab_size
        or model.loss_function is not ForCausalLMLoss
        or any(param.device != head.weight.device for param in model.parameters())
    ):
        return False

    transform = resolve_head_transform(model)
    warm_frozen_head_loss(head.weight)
    stock_forward = model.forward

    @wraps(stock_forward)
    def forward(*args, **kwargs):
        input_ids, labels = kwargs.get("input_ids"), kwargs.get("labels")
        return_dict = kwargs.get("return_dict")
        if (
            args
            or not model.training
            or not torch.is_grad_enabled()
            or not uses_muse_glimmer_kernels()
            or not _TEXT_SFT_KEYS.issuperset(kwargs)
            or kwargs.get("use_cache") is not False
            or kwargs.get("inputs_embeds") is not None
            or not model.config.return_dict
            or (return_dict is not None and return_dict is not True)
            or not isinstance(input_ids, torch.Tensor)
            or not isinstance(labels, torch.Tensor)
            or labels.ndim != 2
            or input_ids.shape != labels.shape
            or input_ids.device != head.weight.device
            or labels.device != head.weight.device
            or model.lm_head is not head
            or not _is_plain_frozen_head(head)
            or not _supports_head_device(head.weight)
            or model.loss_function is not ForCausalLMLoss
        ):
            return stock_forward(*args, **kwargs)

        kwargs.pop("labels")
        kwargs.pop("return_dict", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        targets = shift_labels_left(labels)
        # Keep the composite's input embedding and media placeholder handling; only replace the head.
        outputs = model.model(**kwargs)
        loss, correct_count, entropy_sum, local_count = frozen_head_loss(
            outputs.last_hidden_state, head, transform, targets, num_items_in_batch
        )
        record_entropy(entropy_sum, local_count)
        result = MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        result["token_accuracy"] = correct_count / local_count.clamp_min(1)
        return result

    model.forward = forward
    return True
