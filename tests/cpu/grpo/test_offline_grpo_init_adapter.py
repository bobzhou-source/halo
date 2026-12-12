"""Warm-start a real Offline GRPO policy and reload the adapter that its saver writes."""

from dataclasses import replace

import pytest
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.finalization import finalize_loaded_model
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from scripts.training.grpo import offline
from tests.common.length_deal import tiny_llama
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer, offline_grpo_config, offline_grpo_dataset


@pytest.fixture
def adapter_run(tmp_path):
    base_dir = tmp_path / "base"
    tiny_llama(len(OFFLINE_VOCAB), seed=7).save_pretrained(base_dir)
    model_config = ModelArguments(
        model_name_or_path=str(base_dir),
        use_peft=True,
        lora_r=2,
        lora_alpha=4,
        lora_dropout=0.0,
        lora_target_modules=["v_proj"],
    )
    source = get_peft_model(
        _load_base(model_config),
        LoraConfig(r=2, lora_alpha=4, target_modules=["v_proj"], task_type=TaskType.CAUSAL_LM),
    )
    with torch.no_grad():
        for name, param in source.named_parameters():
            if ".lora_B." in name:
                param.fill_(0.15)
    adapter_dir = tmp_path / "init"
    source.save_pretrained(adapter_dir)
    return OfflineGRPOScriptArguments(init_adapter=str(adapter_dir)), model_config, source


def _load_base(model_config):
    model = AutoModelForCausalLM.from_pretrained(model_config.model_name_or_path, attn_implementation="sdpa")
    finalize_loaded_model(model)
    return model


@torch.no_grad()
def _logits(model):
    return model.eval()(input_ids=torch.tensor([[3, 4, 5, 6]]), use_cache=False).logits


def test_warm_start_trains_and_saves_one_adapter_over_the_original_reference(adapter_run, tmp_path):
    script, model_config, stage_one = adapter_run
    output = tmp_path / "grpo"
    training = offline_grpo_config(
        str(output),
        steps=1,
        save_steps=1,
        seed=0,
        kl_beta=0.2,
        evaluate=False,
        use_cpu=True,
        bf16=False,
        gradient_checkpointing=False,
        use_chunked_grpo_logprobs=False,
        dataset_num_proc=1,
    )
    config = offline._read_init_adapter_config(script, training, model_config, ParallelismArguments())
    base = _load_base(model_config)
    original_logits = _logits(base)
    policy = offline._load_init_adapter(base, script.init_adapter, config, model_config)
    trainer = OfflineGRPOTrainer(
        model=policy,
        args=training,
        processing_class=make_offline_tokenizer(),
        train_dataset=offline_grpo_dataset(2),
        parallelism_config=ParallelismConfig(),
        resume_checkpoint=None,
        moe_balancing="none",
    )

    seeded_logits = _logits(stage_one)
    assert not torch.allclose(original_logits, seeded_logits)
    torch.testing.assert_close(_logits(trainer.model), seeded_logits, rtol=0, atol=0)
    with trainer._reference_policy() as reference:
        torch.testing.assert_close(_logits(reference), original_logits, rtol=0, atol=0)

    trainer.train()
    trained_logits = _logits(trainer.model)
    assert not torch.allclose(trained_logits, seeded_logits)
    with trainer._reference_policy() as reference:
        torch.testing.assert_close(_logits(reference), original_logits, rtol=0, atol=0)

    trainer.save_model()
    for folder in (output, output / "checkpoint-1"):
        reloaded = PeftModel.from_pretrained(_load_base(model_config), folder)
        torch.testing.assert_close(_logits(reloaded), trained_logits, rtol=0, atol=0)
        with reloaded.disable_adapter():
            torch.testing.assert_close(_logits(reloaded), original_logits, rtol=0, atol=0)


@pytest.mark.parametrize("resume", [True, "checkpoint-25"])
def test_warm_start_cannot_resume(adapter_run, tmp_path, resume):
    script, model_config, _ = adapter_run
    training = OfflineGRPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, resume_from_checkpoint=resume)
    with pytest.raises(ValueError, match="cannot combine with resume_from_checkpoint"):
        offline._read_init_adapter_config(script, training, model_config, ParallelismArguments())


def test_warm_start_refuses_incompatible_run_options(adapter_run, tmp_path, subtests):
    script, model_config, _ = adapter_run
    training = OfflineGRPOConfig(output_dir=str(tmp_path), bf16=False, use_cpu=True)
    for overrides, parallel, match in (
        ({"use_peft": False}, {}, "requires use_peft"),
        ({"lora_r": 8}, {}, "lora_r=2"),
        ({"lora_alpha": 16}, {}, "lora_alpha=4"),
        ({"load_in_4bit": True}, {}, "load_in_4bit"),
        ({}, {"expert_parallel_size": 2}, "expert_parallel_size"),
        ({}, {"merge_expert_lora_on_save": True}, "merge_expert_lora_on_save"),
    ):
        with subtests.test(match):
            with pytest.raises(ValueError, match=match):
                offline._read_init_adapter_config(
                    script, training, replace(model_config, **overrides), ParallelismArguments(**parallel)
                )


@pytest.mark.parametrize(
    ("defect", "message"),
    [("base", "original base"), ("targets", "different modules"), ("tensor", "missing from the file")],
)
def test_warm_start_refuses_an_incompatible_adapter(adapter_run, tmp_path, defect, message):
    script, model_config, _ = adapter_run
    training = OfflineGRPOConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False)
    config = offline._read_init_adapter_config(script, training, model_config, ParallelismArguments())
    if defect == "base":
        other_base = tmp_path / "different-base"
        tiny_llama(len(OFFLINE_VOCAB), seed=8).save_pretrained(other_base)
        model_config = replace(model_config, model_name_or_path=str(other_base))
    elif defect == "targets":
        model_config = replace(model_config, lora_target_modules=["q_proj"])
    else:
        tensor_file = tmp_path / "init" / ADAPTER_SAFETENSORS_FILE
        tensors = load_file(tensor_file)
        del tensors[next(iter(tensors))]
        save_file(tensors, tensor_file)
    error_type = RuntimeError if defect == "tensor" else ValueError
    with pytest.raises(error_type, match=message):
        offline._load_init_adapter(_load_base(model_config), script.init_adapter, config, model_config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
