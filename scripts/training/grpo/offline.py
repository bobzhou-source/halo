#!/usr/bin/env python
"""Distributed offline GRPO: group-relative policy optimization over pre-computed completions and rewards.

An image run (a multimodal checkpoint whose prompts carry images) passes raw rows through: the trainer renders and
tokenizes them with the processor. It supports neither CP nor PP."""

import json
from functools import partial
from pathlib import Path

from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model
from transformers import PreTrainedModel

from halo.callbacks.balancing import BalancingBiasCallback
from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.checkpoint.format import ROUTER_BALANCING_BIASES_FILE, TRAINING_PROVENANCE_FILE
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.checkpoint.sidecars import PROVENANCE_GPT_OSS_SINKS
from halo.checkpoint.weights_source import weights_read_at, weights_read_from
from halo.config_validation import reject_unsupported_args
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template, warn_if_reply_misses_generation_prompt
from halo.data.collators.offline_grpo import COMPLETION_SPANS_COLUMN
from halo.data.conversation import chat_template_kwargs, reject_image_content, template_column_kwargs
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.prompt_completion import assistant_spans, render_prompt_completions
from halo.data.pipeline.text_rows import prepare_generative_row
from halo.data.render_columns import alias_images_column, render_column_checks_across_ranks
from halo.data.vlm_detection import reject_image_columns, reject_preprocessed_pixel_columns
from halo.distributed.parallelism_rules import AXES
from halo.entrypoints.data_setup import (
    apply_vision_options,
    load_script_datasets,
    log_script_dataset_examples,
    resolve_preference_vlm_run,
)
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_export_processor,
    load_model_and_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (
    ScriptContext,
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import is_kbit_quantized, resolve_training_dtype
from halo.model_loading.parallel.frozen_models import load_frozen_reference_model
from halo.model_loading.parallel.loader import resolve_policy_attn_implementation
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import (
    build_peft_config,
    configure_adapter_training,
    verify_adapters_trainable,
    wraps_in_peft_model,
)
from halo.models.attention.gpt_oss_sinks import SinksPolicy, stamped_sinks_policy
from halo.models.peft_adapters import has_adapter_layers
from halo.models.peft_targets import lora_target_paths
from halo.runtime.collectives import barrier
from halo.runtime.ranks import get_global_world_size
from halo.trainers.grpo.offline.offline_rules import (
    forwards_rows_alone,
    reject_image_batches_cut_per_row,
    reject_offline_vlm_parallelism,
    reject_unsupported_reference_input,
)
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def _read_init_adapter_config(
    args: OfflineGRPOScriptArguments,
    training_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    dist_args: ParallelismArguments,
) -> LoraConfig:
    """Read and validate the local LoRA config before loading the base or its dataset."""
    if training_config.resume_from_checkpoint:
        raise ValueError(
            "init_adapter starts a fresh run and cannot combine with resume_from_checkpoint. "
            "Unset resume_from_checkpoint to warm start, or unset init_adapter to resume."
        )
    if get_global_world_size() != 1:
        raise ValueError("init_adapter requires a single GPU. Launch with one process.")
    if not model_config.use_peft:
        raise ValueError("init_adapter requires use_peft: true to train the loaded LoRA adapter.")
    reject_unsupported_args(
        "init_adapter",
        **{axis.flag: getattr(dist_args, axis.flag) != 1 for axis in AXES},
        fsdp=training_config.fsdp,
        deepspeed=training_config.deepspeed,
        load_in_4bit=model_config.load_in_4bit,
        load_in_8bit=model_config.load_in_8bit,
        init_from_scratch=dist_args.init_from_scratch,
        frozen_quantized_experts=dist_args.frozen_quantized_experts,
        merge_expert_lora_on_save=dist_args.merge_expert_lora_on_save,
        save_sharded_ep=args.save_sharded_ep,
        freeze_layers_patterns=args.freeze_layers_patterns,
        unfreeze_layers_patterns=args.unfreeze_layers_patterns,
        train_sinks=args.train_sinks,
        added_special_tokens=args.added_special_tokens,
        images_field=args.images_field,
        lora_target_parameters=model_config.lora_target_parameters,
        lora_modules_to_save=model_config.lora_modules_to_save,
    )
    path = Path(args.init_adapter)
    if not path.is_dir():
        raise ValueError(f"init_adapter must name a local PEFT adapter directory, got {str(path)!r}.")
    try:
        config = PeftConfig.from_pretrained(path)
    except KeyError as exc:
        raise ValueError("init_adapter requires a stock PEFT LoRA adapter, without native expert adapters.") from exc
    if not isinstance(config, LoraConfig) or config.task_type != TaskType.CAUSAL_LM:
        raise ValueError("init_adapter requires a PEFT LoRA adapter with task_type=CAUSAL_LM.")
    for name, saved, requested in (
        ("lora_r", config.r, model_config.lora_r),
        ("lora_alpha", config.lora_alpha, model_config.lora_alpha),
        ("use_rslora", config.use_rslora, model_config.use_rslora),
        ("use_dora", config.use_dora, model_config.use_dora),
        ("lora_task_type", config.task_type, model_config.lora_task_type),
    ):
        if saved != requested:
            raise ValueError(f"init_adapter has {name}={saved!r}. Set {name}={saved!r} instead of {requested!r}.")
    reject_unsupported_args(
        "init_adapter checkpoint",
        rank_pattern=config.rank_pattern,
        alpha_pattern=config.alpha_pattern,
        bias=config.bias != "none",
        lora_bias=config.lora_bias,
        layer_replication=config.layer_replication,
        megatron_config=config.megatron_config,
        init_lora_weights=not isinstance(config.init_lora_weights, bool),
        alora_invocation_tokens=config.alora_invocation_tokens,
        arrow_config=config.arrow_config,
        kasa_config=config.kasa_config,
        monteclora_config=config.monteclora_config,
        use_bdlora=config.use_bdlora,
        use_qalora=config.use_qalora,
        velora_config=config.velora_config,
        target_parameters=config.target_parameters,
        modules_to_save=config.modules_to_save,
        trainable_token_indices=config.trainable_token_indices,
        router_balancing_biases=(path / ROUTER_BALANCING_BIASES_FILE).is_file(),
    )
    return config


def _require_init_adapter_base(model: PreTrainedModel, adapter_dir: str, config: LoraConfig) -> str:
    """Return the loaded source or refuse a base that differs with adapters disabled."""
    source, revision = weights_read_from(model), weights_read_at(model)
    saved_base = config.base_model_name_or_path
    local = source is not None and Path(source).is_dir()
    same_base = source == saved_base
    if source is not None and saved_base and local:
        same_base = Path(source).resolve() == Path(saved_base).resolve()
    if source is None or not same_base or config.revision != revision or (not local and revision is None):
        raise ValueError(
            f"init_adapter records base {saved_base!r} at revision {config.revision!r}, but the policy loaded "
            f"{source!r} at {revision!r}. Set model_name_or_path and model_revision to the original base "
            "recorded by the adapter; for a Hub base, the adapter must record the exact commit."
        )
    provenance_path = Path(adapter_dir) / TRAINING_PROVENANCE_FILE
    if provenance_path.is_file():
        with provenance_path.open() as fh:
            saved_sinks = json.load(fh).get(PROVENANCE_GPT_OSS_SINKS)
    else:
        saved_sinks = None
    live_sinks = stamped_sinks_policy(model)
    if (saved_sinks is not None or live_sinks is not None) and (saved_sinks or SinksPolicy.LIVE) != live_sinks:
        raise ValueError(
            "init_adapter and the policy use different GptOss attention sinks. Match reset_sinks to the "
            "adapter's training provenance; a stock PEFT adapter without this record uses live sinks."
        )
    if is_kbit_quantized(model) or has_adapter_layers(model):
        raise ValueError("init_adapter requires an unquantized base checkpoint with no adapters already attached.")
    return source


def _load_init_adapter(
    model: PreTrainedModel, adapter_dir: str, config: LoraConfig, model_config: ModelArguments
) -> PeftModel:
    """Load one trainable adapter on the frozen base; an incomplete adapter raises before training."""
    source = _require_init_adapter_base(model, adapter_dir, config)
    saved_targets = lora_target_paths(model, config)
    embedding_modules = (model.get_input_embeddings(), model.get_output_embeddings())
    if any(name in saved_targets and module in embedding_modules for name, module in model.named_modules()):
        raise ValueError("init_adapter does not support LoRA on embeddings or the output head. Use layer projections.")
    if model_config.lora_target_modules is not None:
        expected = build_peft_config(model, model_config)
        if saved_targets != lora_target_paths(model, expected):
            raise ValueError(
                "init_adapter and lora_target_modules select different modules. Match the checkpoint's targets "
                "or omit lora_target_modules to use the targets saved with the adapter."
            )
    # The run controls dropout; the checkpoint controls the adapter layout and initial weights.
    config.lora_dropout = model_config.lora_dropout
    config.inference_mode = False
    policy = get_peft_model(model, config)
    config.base_model_name_or_path = source
    if restore_adapters(adapter_dir, policy, is_cp_mode=False) is None:
        raise ValueError(
            f"init_adapter at {adapter_dir!r} has no PEFT adapter weights. Use a complete adapter export."
        )
    verify_adapters_trainable(policy)
    return policy


def render_offline_grpo_row(row, tokenizer, tools_field: str | None, reasoning_effort_field: str | None):
    reject_image_content(row["prompt"], "offline GRPO field 'prompt'")
    for completion in row["completions"]:
        reject_image_content(completion, "offline GRPO field 'completions'")
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
    )
    render = partial(render_chat_template, tokenizer, **template_kwargs)
    prompt_text, completion_texts = render_prompt_completions(
        render, row["prompt"], [("completions", completion) for completion in row["completions"]]
    )
    # A multi-turn completion (tool replies, user turns) trains on its assistant turns alone.
    row[COMPLETION_SPANS_COLUMN] = [
        assistant_spans(render, row["prompt"], prompt_text, messages, text)
        for messages, text in zip(row["completions"], completion_texts, strict=True)
    ]
    row["prompt"], row["completions"] = prompt_text, completion_texts
    return row


def _load_kl_reference(
    args,
    context: ScriptContext,
    offline_grpo_config: OfflineGRPOConfig,
    model_config: ModelArguments,
    *,
    policy,
    tokenizer,
    peft_config,
    attn_default: str | None,
    is_vlm: bool,
):
    """The frozen KL reference the trainer cannot derive from ``policy``, or ``None``. Full fine-tuning sweeps raw
    run-start scores once; only native expert LoRA needs a live, unadapted base, loaded from the configured model, not
    a trained resume checkpoint."""
    if not OfflineGRPOTrainer.requires_ref_model(policy, offline_grpo_config, context.parallelism_config, peft_config):
        return None
    return load_frozen_reference_model(
        args,
        model_config,
        offline_grpo_config,
        tokenizer,
        model_config.model_name_or_path,
        is_vlm=is_vlm,
        reset_sinks=args.reset_sinks,
        attn_default=attn_default,
    )


def _reject_image_batches_cut_per_row(
    args, offline_grpo_config, model_config, dist_args, parallelism_config, requested_attn
) -> None:
    """COLLECTIVE. The trainer's refusal of an image batch its chunked path would cut per row, read off the checkpoint
    config and the backend the load will resolve, so it raises before any weight is read."""
    checkpoint_config, _ = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    if checkpoint_config is None or not (
        offline_grpo_config.use_chunked_grpo_logprobs
        or forwards_rows_alone(offline_grpo_config, parallelism_config, checkpoint_config)
    ):
        return
    planned_attn = resolve_policy_attn_implementation(
        checkpoint_config,
        requested_attn,
        resolve_training_dtype(offline_grpo_config),
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
        sinks_drawn=dist_args.init_from_scratch,
    )
    reject_image_batches_cut_per_row(offline_grpo_config, checkpoint_config, planned_attn)


def main():
    args, offline_grpo_config, model_config, dist_args = parse_script_args(
        OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )

    init_adapter_path = args.init_adapter
    init_adapter_config = (
        _read_init_adapter_config(args, offline_grpo_config, model_config, dist_args) if init_adapter_path else None
    )
    if init_adapter_config is not None and offline_grpo_config.device.type != "cuda":
        raise ValueError("init_adapter requires a single CUDA GPU. Launch with one process and unset use_cpu.")
    context = init_training_script(
        args,
        offline_grpo_config,
        model_config,
        dist_args,
        script_prefix="offline-grpo",
        trainer_cls=OfflineGRPOTrainer,
    )
    parallelism_config = context.parallelism_config
    if init_adapter_config is not None and parallelism_config.expert_lora is not None:
        raise ValueError("init_adapter does not create native expert LoRA. Use the saved PEFT module targets.")

    ds, dataset_presharded = load_script_datasets(
        args,
        parallelism_config,
        conversation_field=args.conversation_field,
    )
    ds = alias_images_column(ds, args.images_field, str(args.dataset))
    # Decided before the model load, which needs the processor for an image run, so its refusals below raise before
    # any weight is read.
    is_vlm = resolve_preference_vlm_run(
        args, model_config, ds, text_only_model=args.text_only_model, method="Offline GRPO"
    )
    if is_vlm:
        if init_adapter_config is not None:
            raise ValueError("init_adapter supports text rows only. Remove it for an Offline GRPO image run.")
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            reject_preprocessed_pixel_columns(ds, "Offline GRPO")
        reject_offline_vlm_parallelism(parallelism_config)
        # The trainer's image row map templates the prompt with no template column, and the generation prompts are
        # rendered as text.
        reject_unsupported_args(
            "Offline GRPO on image data",
            generate_eval_examples=args.generate_eval_examples,
            **template_column_kwargs(args),
        )
    else:
        with render_column_checks_across_ranks(str(args.dataset), sharded=dataset_presharded):
            reject_image_columns(ds, "Offline GRPO")
    # The trainer refuses the same splits at construction; checked here, before the model load.
    reject_unsupported_reference_input(
        ds["train"],
        ds["test"],
        active=OfflineGRPOTrainer.sweeps_run_start_reference(
            model_config.model_name_or_path,
            offline_grpo_config.kl_beta,
            parallelism_config,
            peft=init_adapter_config is not None or wraps_in_peft_model(model_config),
        ),
        presharded=dataset_presharded,
    )

    # Padded batches: the CP collator right-pads full rows, the non-CP layout left-pads prompts.
    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=parallelism_config.is_cp_mode
    )
    if is_vlm:
        _reject_image_batches_cut_per_row(
            args, offline_grpo_config, model_config, dist_args, parallelism_config, requested_attn
        )
        policy = load_policy_model(
            context, offline_grpo_config, model_config, args, vlm_run=is_vlm, attn_default=requested_attn
        )
        model, tokenizer = policy.model, policy.tokenizer
    else:
        model, tokenizer = load_model_and_tokenizer(
            context, offline_grpo_config, model_config, args, attn_default=requested_attn
        )

    # Both budgets are truncation caps here, and either may be null ("no cap"), so the tokenizer is
    # pinned only when they jointly bound the sequence.
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=offline_grpo_config.max_prompt_length,
        max_completion_length=offline_grpo_config.max_completion_length,
    )

    # A chat_template override reaches the processor that renders an image run's prompts.
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer) if is_vlm else tokenizer

    if init_adapter_config is None or init_adapter_path is None:
        peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    else:
        model = _load_init_adapter(model, init_adapter_path, init_adapter_config, model_config)
        peft_config = None
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)

    ref_model = _load_kl_reference(
        args,
        context,
        offline_grpo_config,
        model_config,
        policy=model,
        tokenizer=tokenizer,
        peft_config=peft_config,
        attn_default=requested_attn,
        is_vlm=is_vlm,
    )

    log_model_info(model, tokenizer)

    map_kwargs = {"num_proc": resolve_map_num_proc(offline_grpo_config.dataset_num_proc)}

    warn_if_reply_misses_generation_prompt(processing_class)
    # An image run's rows reach the trainer untemplated: its map renders them through the processor.
    ds_processed = (
        ds
        if is_vlm
        else coordinated_map(
            ds,
            partial(render_offline_grpo_row, tokenizer=tokenizer, **template_column_kwargs(args)),
            desc="Applying chat templates",
            **map_kwargs,
        )
    )

    # Only when the callback will consume it: the prep tokenizes the whole test split.
    generate_dataset = (
        coordinated_map(
            ds["test"],
            partial(
                prepare_generative_row,
                tokenizer=tokenizer,
                max_length=offline_grpo_config.max_prompt_length,
                **template_column_kwargs(args),
            ),
            desc="Preparing generation dataset",
            **map_kwargs,
        )
        if args.generate_eval_examples
        else None
    )

    train_dataset = ds_processed["train"]
    eval_dataset = ds_processed["test"]

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset},
        tokenizer,
        args,
        offline_grpo_config,
    )

    callbacks = configure_balancing_and_build_callbacks(
        args,
        offline_grpo_config,
        model,
        context,
        generate_callback=GenerateExamplesCallback.from_config(args, offline_grpo_config, generate_dataset, tokenizer),
        multimodal_rows=is_vlm,
    )

    if init_adapter_config is not None and any(isinstance(cb, BalancingBiasCallback) for cb in callbacks):
        raise ValueError(
            "init_adapter requires a frozen reference base, but router balancing would update it. Set moe_balancing: none."
        )

    barrier()

    # An image run's processing_class is the processor already, which the export saves.
    export_processor = None if is_vlm else load_export_processor(model_config, args, tokenizer)
    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        ref_model=ref_model,
        callbacks=callbacks,
        resume_checkpoint=context.resume_checkpoint,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
        is_vlm=is_vlm,
    )
    trainer.export_processing_class = export_processor
    run_trainer(
        trainer,
        context,
        method_name="Offline GRPO",
        extra_start_log=[f"modality: {'vlm' if is_vlm else 'text'}"],
    )
    # The final export includes the EMA weights if enabled; step checkpoints keep the optimizer's weights.
    if init_adapter_config is not None or offline_grpo_config.polyak_ema_decay is not None:
        trainer.save_model()


if __name__ == "__main__":
    with_distributed_teardown(main)()
