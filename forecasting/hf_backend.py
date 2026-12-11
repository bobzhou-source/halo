"""Transformers sampling for the forecast eval, for an image without vLLM (the public ``halo:hopper`` image).

Same prompts, sampling and record schema as the vLLM path: left-padded batches sorted by prompt length, the
checkpoint's ``generation_config`` (top_k 64, which vLLM also reads) under the run's temperature and top_p.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForImageTextToText, PreTrainedModel, set_seed

from forecasting import generate
from halo.log import info_logger
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches

# halo's import leaves the root logger at WARNING.
logger = info_logger(__name__)


def load_model(model_id: str, revision: str, adapter: str) -> PreTrainedModel:
    """The bf16 release sharded over every visible GPU (``device_map="auto"``), with ``adapter`` loaded by PEFT."""
    configure_float32_matmul_precision()
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    # Plain SDPA reads each layer's window off its mask under a KV cache; the flex-sliding kernel is a training path.
    apply_family_patches(config, None)
    model = from_pretrained_verified(
        AutoModelForImageTextToText,
        model_id,
        config=config,
        revision=revision,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    finalize_loaded_model(model)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def sample(
    model: PreTrainedModel,
    tokenizer: Any,
    prompts: list[list[int]],
    *,
    seed: int,
    batch_size: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """One completion record per prompt, in input order. The draws depend on ``seed`` and the batch composition."""
    set_seed(seed)
    pad = tokenizer.pad_token_id
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    device = model.get_input_embeddings().weight.device
    order = sorted(range(len(prompts)), key=lambda index: len(prompts[index]))
    records: list[dict[str, Any] | None] = [None] * len(prompts)

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=False)

    started = time.monotonic()
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        width = max(len(prompts[index]) for index in batch)
        input_ids = torch.tensor(
            [[pad] * (width - len(prompts[index])) + prompts[index] for index in batch], device=device
        )
        attention_mask = torch.tensor(
            [[0] * (width - len(prompts[index])) + [1] * len(prompts[index]) for index in batch], device=device
        )
        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_tokens,
                pad_token_id=pad,
            )
        for index, row in zip(batch, output[:, width:].tolist(), strict=True):
            records[index] = generate.completion_from_tokens(
                row, eos_ids=eos_ids, decode=decode, prompt_tokens=len(prompts[index])
            )
        logger.info(f"hf seed {seed}: {start + len(batch)}/{len(order)} in {time.monotonic() - started:.0f} s")
    return records
