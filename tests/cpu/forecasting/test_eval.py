"""Pure checks for rollout generation, eval scoring, the general-capability checkers, and the LoRA recipes."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest

from forecasting.eval import (
    compare_results,
    format_comparison,
    load_forecast_rows,
    parse_args,
    parse_candidates,
    reject_repo_output,
    resolve_backend,
    score_predictions,
)
from forecasting.general_check import (
    accuracy_difference,
    check_instruction,
    gsm_correct,
    instruction_items,
    mmlu_correct,
    probe_imports,
)
from forecasting.generate import (
    H200_DOLLARS_PER_HOUR,
    _drop_unmaterialized,
    assert_reasoning_template,
    build_serve_command,
    channels_merged,
    choose_lengths,
    coerce_label,
    completion_from_tokens,
    extrapolate_training_cost,
    overlay_yaml_keys,
    percentiles,
    render_probe,
    request_seed,
    rollout_row,
    sample_seed,
    split_reasoning,
    training_rows_from_rollouts,
    validate_rollout,
    yaml_scalar,
)
from forecasting.train_log import classify_lora_names, lora_tensor_names, parse_train_log, redact

_ROOT = Path(__file__).resolve().parents[3]
_RECIPE = _ROOT / "examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-lora.yaml"
_PERMUTED = _ROOT / "examples/grpo/offline/muse_glimmer/offline-grpo-muse-glimmer-30b-forecasting-lora-permuted.yaml"
_LORA = (
    r"'.*language_model\.layers\.\d+\."
    r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'"
)
_REQUIRED_KEYS = {
    "model_name_or_path",
    "model_revision",
    "use_liger_kernel",
    "dataset",
    "loss_type",
    "kl_beta",
    "use_chunked_grpo_logprobs",
    "gradient_checkpointing",
    "adam_beta1",
    "adam_epsilon",
    "use_peft",
    "lora_r",
    "lora_alpha",
    "lora_dropout",
    "lora_target_modules",
    "chat_template",
    "force_chat_template",
    "reasoning_effort_field",
    "generate_eval_examples",
    "save_only_model",
    "resume_from_checkpoint",
    "remove_unused_columns",
}


def _active(text: str) -> dict[str, str]:
    keys = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or line.startswith((" ", "\t")):
            continue
        key, separator, value = line.partition(":")
        if separator:
            keys[key.strip()] = value.strip()
    return keys


def _completion(content: str, reasoning: str = "") -> list[dict[str, str]]:
    return [{"role": "assistant", "reasoning_content": reasoning, "content": content}]


def _rollout(content: str, *, label: int = 1, reasoning: str = "thought") -> dict:
    return rollout_row(
        item_id="item-a",
        label=label,
        prompt=[{"role": "user", "content": "Will it happen?"}],
        reasoning_effort="medium",
        completions=[_completion(content, reasoning)],
        finish_reasons=["stop"],
        completion_tokens=[12],
        prompt_tokens=40,
    )


def _forecast(item_id: str, seed: int, label: int, probability: float | None) -> dict:
    return {
        "id": item_id,
        "seed": seed,
        "label": label,
        "probability": probability,
        "content": "",
        "reasoning_content": "",
        "finish_reason": "stop",
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "model": "meta-models/Muse-Glimmer-30B",
    }


def _write_result(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps({"predictions": rows}) + "\n", encoding="utf-8")


def test_sample_seed_is_stable_and_changes_with_the_item_and_index():
    assert sample_seed("item", 0, 1) == sample_seed("item", 0, 1)
    assert sample_seed("item", 0, 1) != sample_seed("item", 1, 1)
    assert sample_seed("item", 0, 1) != sample_seed("other", 0, 1)
    assert 0 <= sample_seed("item", 3, 2) <= 2**31 - 1
    assert request_seed("item", 0, 2, per_sample=False) == 2
    assert request_seed("item", 4, 2, per_sample=False) == 2


def test_rollout_row_has_the_contract_fields_and_rejects_a_short_group():
    row = _rollout("<answer>0.25</answer>")
    for key in ("id", "label", "prompt", "reasoning_effort", "completions", "finish_reasons", "completion_tokens"):
        assert key in row
    assert row["completions"][0][0]["reasoning_content"] == "thought"
    assert row["completions"][0][0]["content"] == "<answer>0.25</answer>"
    broken = dict(row)
    broken["finish_reasons"] = []
    with pytest.raises(ValueError, match="differ in length"):
        validate_rollout(broken)


def test_training_reward_uses_the_final_channel_paper_log_score():
    good = _rollout("<answer>0.8</answer>", reasoning="<answer>0.1</answer>", label=1)
    missing = _rollout("no probability here", label=1)
    built = training_rows_from_rollouts([good, missing])
    assert built[0]["rewards"][0] == pytest.approx(math.log(0.8))
    assert built[1]["rewards"][0] == pytest.approx(math.log(0.001))
    assert set(built[0]) == {"prompt", "completions", "rewards", "reasoning_effort"}
    assert built[0]["reasoning_effort"] == "medium"


def test_label_rejects_booleans():
    with pytest.raises(ValueError, match="label"):
        coerce_label(True)


def test_drop_unmaterialized_removes_a_pointer_shard_and_keeps_a_real_one(tmp_path):
    snapshot = tmp_path / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    blob = tmp_path / "blobs" / "abc"
    blob.parent.mkdir()
    blob.write_text("pointer")
    shard = snapshot / "model.safetensors"
    shard.symlink_to("../../blobs/abc")
    (snapshot / "config.json").write_text("{}\n", encoding="utf-8")
    header = b'{"weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'
    real = snapshot / "real.safetensors"
    real.write_bytes(len(header).to_bytes(8, "little") + header + (b"x" * 1_000_000))
    removed = _drop_unmaterialized(snapshot)
    assert removed == ["model.safetensors"]
    assert not shard.exists()
    assert not blob.exists()
    assert real.stat().st_size >= 1_000_000
    assert (snapshot / "config.json").is_file()


def test_percentiles_and_length_caps():
    summary = percentiles([1, 2, 3, 4, 5])
    assert summary["p50"] == pytest.approx(3)
    assert summary["max"] == 5
    assert percentiles([8]) == {"min": 8, "p50": 8, "p95": 8, "max": 8, "n": 1}
    uncapped = choose_lengths({"p95": 1000, "max": 1100}, {"p95": 1000, "max": 1400}, 0.0)
    assert uncapped == {"max_prompt_length": 1280, "max_completion_length": 1280}
    censored = choose_lengths({"p95": 100, "max": 100}, {"p95": 8000, "max": 8192}, 0.5)
    assert censored["max_completion_length"] == 8192


def test_overlay_keeps_commented_keys_and_appends_new_ones():
    text = "# polyak_ema_decay: 0.995\nkl_beta: 0.04\n# advantage_clip_min: -2.0\n"
    updated = overlay_yaml_keys(text, {"kl_beta": yaml_scalar(0.1), "max_steps": yaml_scalar(8)})
    assert "# polyak_ema_decay: 0.995" in updated
    assert "# advantage_clip_min: -2.0" in updated
    assert "kl_beta: 0.1" in updated
    assert "kl_beta: 0.04" not in updated
    assert updated.rstrip().endswith("max_steps: 8")
    assert yaml_scalar(3.0) == "3.0"
    assert yaml_scalar("/mnt/ftmeta/rollouts/closed_book_train.jsonl").startswith("/mnt/")


def test_serve_command_pins_the_parser_and_adds_lora_only_with_an_adapter():
    command = build_serve_command(
        model="meta-models/Muse-Glimmer-30B",
        revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
        template="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        served_model_name="meta-models/Muse-Glimmer-30B",
        port=8000,
        max_model_len=4096,
        max_num_seqs=8,
        gpu_memory_utilization=0.9,
    )
    assert command[command.index("--reasoning-parser") + 1] == "muse_glimmer"
    assert command[command.index("--tool-call-parser") + 1] == "muse_glimmer"
    assert "--revision" in command
    assert "--chat-template" in command
    assert "--enable-lora" not in command
    assert "--tensor-parallel-size" not in command
    with_adapter = build_serve_command(
        model="meta-models/Muse-Glimmer-30B",
        revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
        template="template.jinja",
        served_model_name="meta-models/Muse-Glimmer-30B",
        port=8000,
        max_model_len=4096,
        max_num_seqs=8,
        gpu_memory_utilization=0.9,
        loras={"raw-100": "/mnt/a/checkpoint-100", "ema-100": "/mnt/a/checkpoint-100/ema-adapter"},
        tensor_parallel_size=2,
    )
    assert with_adapter[with_adapter.index("--tensor-parallel-size") + 1] == "2"
    assert with_adapter[with_adapter.index("--max-lora-rank") + 1] == "64"
    assert with_adapter[with_adapter.index("--max-loras") + 1] == "2"
    modules = with_adapter[with_adapter.index("--lora-modules") + 1 :]
    assert modules == ["raw-100=/mnt/a/checkpoint-100", "ema-100=/mnt/a/checkpoint-100/ema-adapter"]


def test_template_probe_requires_effort_and_refuses_a_date():
    assert_reasoning_template("Reasoning strength: high.\n<|start|>assistant")
    with pytest.raises(RuntimeError, match="Reasoning strength: high"):
        assert_reasoning_template("Reasoning strength: medium.\n<|start|>assistant")
    with pytest.raises(RuntimeError, match="current date"):
        assert_reasoning_template("Reasoning strength: high.\nCurrent date: 2020-01-01.\n<|start|>assistant")

    seen = {}

    class _Tokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            seen["kwargs"] = kwargs
            seen["messages"] = messages
            return "Reasoning strength: high.\n<|start|>assistant"

    assert render_probe(_Tokenizer()).endswith("<|start|>assistant")
    assert seen["kwargs"] == {"reasoning_effort": "high"}
    assert "current_date" not in seen["kwargs"]


def test_split_reasoning_matches_the_vllm_parser():
    closed = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|><answer>0.3</answer>"
    assert split_reasoning(closed) == ("<answer>0.3</answer>", "think")
    assert split_reasoning(" to=self<|message|>cut off mid-") == ("", "cut off mid-")
    assert split_reasoning("<answer>0.3</answer>") == ("<answer>0.3</answer>", "")
    joined = (
        " to=self<|message|>one<|eom|><|start|>assistant to=self<|message|>two<|eom|>"
        "<|start|>assistant to=user<|message|>final"
    )
    assert split_reasoning(joined) == ("final", "one\ntwo")


def test_completion_from_tokens_cuts_at_the_first_eos_and_counts_it():
    text = {1: " to=self<|message|>t<|eom|><|start|>assistant to=user<|message|>", 2: "ans", 9: "<|eot|>", 0: "PAD"}

    def decode(ids):
        return "".join(text[token] for token in ids)

    stopped = completion_from_tokens([1, 2, 9, 0, 0], eos_ids={9}, decode=decode, prompt_tokens=7)
    assert stopped == {
        "content": "ans",
        "reasoning_content": "t",
        "finish_reason": "stop",
        "prompt_tokens": 7,
        "completion_tokens": 3,
    }
    truncated = completion_from_tokens([1, 2, 2], eos_ids={9}, decode=decode, prompt_tokens=7)
    assert truncated["finish_reason"] == "length"
    assert truncated["completion_tokens"] == 3
    assert truncated["content"] == "ansans"


def test_lora_tensor_names_reads_safetensors_headers(tmp_path):
    name = "base_model.model.layers.0.mlp.up_proj.lora_A.weight"
    header = json.dumps(
        {"__metadata__": {"format": "pt"}, name: {"dtype": "BF16", "shape": [8, 4], "data_offsets": [0, 64]}}
    ).encode()
    (tmp_path / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(64))
    assert lora_tensor_names(tmp_path) == [name]


def test_backend_flag_parses_and_resolves():
    assert resolve_backend("hf") == "hf"
    assert resolve_backend("auto") in {"vllm", "hf"}
    args = parse_args(
        ["--data", "rows.jsonl", "--out", "/tmp/ftmeta-eval-test", "--backend", "hf", "--batch-size", "8"]
    )
    assert (args.backend, args.batch_size) == ("hf", 8)
    with pytest.raises(SystemExit):
        parse_args(["--data", "rows.jsonl", "--out", "/tmp/ftmeta-eval-test", "--batch-size", "0"])


def test_channels_merged_sees_reasoning_markup_in_the_final_channel():
    assert channels_merged("<|start|>assistant to=self<|message|>trace")
    assert not channels_merged("<answer>0.2</answer>")


def test_redact_strips_hub_and_api_tokens():
    cleaned = redact("token hf_abcdefghijklmnopqrstuvwxyz and sk-abcDEF123 Bearer abc.def api_key=supersecret")
    assert "hf_abc" not in cleaned
    assert "sk-abc" not in cleaned
    assert "Bearer abc" not in cleaned
    assert "supersecret" not in cleaned
    assert "[redacted]" in cleaned


def test_parse_train_log_uses_steady_step_gaps_not_the_first():
    text = "\n".join(
        [
            "2026-12-11 00:00:00,000 - INFO - halo - {'loss': 1.0, 'epoch': 0.1}",
            "2026-12-11 00:00:30,000 - INFO - halo - {'loss': 0.8, 'epoch': 0.2}",
            "2026-12-11 00:00:40,000 - INFO - halo - {'loss': 0.7, 'epoch': 0.3}",
            "2026-12-11 00:00:50,000 - INFO - halo - {'loss': 0.6, 'epoch': 0.4}",
            "{'train_runtime': 50.0, 'train_steps_per_second': 0.08}",
            "trainable params: 12,345 || all params: 9",
        ]
    )
    parsed = parse_train_log(text)
    assert parsed["losses"] == [1.0, 0.8, 0.7, 0.6]
    assert parsed["first_gap_seconds"] == pytest.approx(30)
    assert parsed["seconds_per_step_median"] == pytest.approx(10)
    assert parsed["trainable_params"] == 12345
    assert parsed["train_runtime_seconds"] == pytest.approx(50)
    quoted = "\n".join(
        [
            "  0%|          | 0/3 [00:00<?, ?it/s]",
            " 33%|███       | 1/3 [00:12<00:24, 12.00s/it]",
            "{'loss': '0.1193', 'grad_norm': '0.3'}",
            " 67%|██████    | 2/3 [00:19<00:09, 9.00s/it]",
            "{'loss': '-0.01748', 'grad_norm': '1.9'}",
            "100%|██████████| 3/3 [00:26<00:00, 7.00s/it]",
            "{'loss': '0.1558', 'grad_norm': '0.5'}",
            "{'train_runtime': '63.7', 'train_steps_per_second': '0.126'}",
            "Number of trainable parameters = 383,385,600",
        ]
    )
    quoted_parsed = parse_train_log(quoted)
    assert quoted_parsed["losses"] == pytest.approx([0.1193, -0.01748, 0.1558])
    assert quoted_parsed["first_gap_seconds"] == pytest.approx(12)
    assert quoted_parsed["seconds_per_step_median"] == pytest.approx(7)
    assert quoted_parsed["train_runtime_seconds"] == pytest.approx(63.7)
    assert quoted_parsed["trainable_params"] == 383_385_600


def test_lora_classifier_counts_52_layers_times_7_projections_and_ignores_the_gate():
    names = []
    for layer in range(52):
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            names.append(f"base.language_model.layers.{layer}.self_attn.{projection}.lora_A.weight")
        for projection in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"base.language_model.layers.{layer}.mlp.{projection}.lora_A.weight")
    names.append("base.language_model.layers.0.self_attn.original_attention.q_proj.lora_A.weight")
    names.append("base.language_model.layers.0.self_attn.gate_proj.lora_A.weight")
    names.append("base.vision_tower.layers.0.self_attn.q_proj.lora_A.weight")
    counted = classify_lora_names(names)
    assert counted["pairs"] == 365  # 52 * 7, plus the original_attention q_proj alias of one layer
    assert counted["layers"] == 52
    assert counted["n_projections"] == 7
    assert counted["ignored_lora_a"] == 2


def test_training_cost_for_the_planned_group_counts():
    plan = extrapolate_training_cost(1500, 8, 1, 8, 60)
    assert plan["steps"] == 1500
    assert plan["hours"] == pytest.approx(25)
    assert plan["dollars"] == pytest.approx(25 * H200_DOLLARS_PER_HOUR)
    larger = extrapolate_training_cost(2500, 8, 1, 8, 60)
    assert larger["steps"] == 2500
    assert larger["dollars"] == pytest.approx(2500 * 60 / 3600 * H200_DOLLARS_PER_HOUR)


def test_metrics_fill_a_missing_probability_with_one_half():
    metrics = score_predictions(
        [
            {"probability": None, "label": 1},
            {"probability": 1.0, "label": 1},
        ]
    )
    assert metrics["malformed_rate"] == pytest.approx(0.5)
    assert metrics["brier"] == pytest.approx(0.125)
    assert metrics["murphy"]["uncertainty"] >= 0


def test_eval_command_parses_and_refuses_an_in_repo_output(tmp_path):
    args = parse_args(
        [
            "--model",
            "meta-models/Muse-Glimmer-30B",
            "--adapter",
            "org/adapter",
            "--data",
            "org/dataset",
            "--split",
            "test",
            "--seeds",
            "0",
            "1",
            "2",
            "--out",
            str(tmp_path / "eval"),
        ]
    )
    assert args.model == "meta-models/Muse-Glimmer-30B"
    assert args.adapter == "org/adapter"
    assert args.split == "test"
    assert args.seeds == [0, 1, 2]
    assert args.max_tokens == 3072 and args.reasoning_effort == "high"
    with pytest.raises(SystemExit, match="inside the repo"):
        parse_args(["--data", "rows.jsonl", "--split", "test", "--out", str(_ROOT / "forecasting" / "out")])
    compared = parse_args(["--compare", "base.json", "trained.json", "--control", "control.json"])
    assert compared.compare[0] == Path("base.json")
    assert compared.control == Path("control.json")


def test_candidates_send_an_empty_path_to_the_base_model_once(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    assert parse_candidates(["base=", f"step-60={adapter}"], "served") == {
        "base": ("served", ""),
        "step-60": ("step-60", str(adapter.resolve())),
    }
    with pytest.raises(SystemExit, match="one NAME= base"):
        parse_candidates(["base=", "again="], "served")


def test_load_rows_filters_the_split_and_rejects_a_missing_label(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "label": 0, "split": "dev", "question": "q"}),
                json.dumps({"id": "b", "label": 1, "split": "test", "question": "q"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert [row["id"] for row in load_forecast_rows(str(path), "test")] == ["b"]
    unlabeled = tmp_path / "bad.jsonl"
    unlabeled.write_text(json.dumps({"id": "c", "split": "test", "question": "q"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="label"):
        load_forecast_rows(str(unlabeled), "test")
    with pytest.raises(SystemExit, match="inside the repo"):
        reject_repo_output(_ROOT / "eval-out")


def test_compare_reports_a_paired_brier_drop_and_rejects_a_mismatch(tmp_path):
    ids = ["a", "b", "c", "d"]
    base = [_forecast(item_id, 0, 0, 0.9) for item_id in ids]
    trained = [_forecast(item_id, 0, 0, 0.1) for item_id in reversed(ids)]
    control = [_forecast(item_id, 0, 0, 0.9) for item_id in ids]
    base_path, trained_path, control_path = (
        tmp_path / "base.json",
        tmp_path / "trained.json",
        tmp_path / "control.json",
    )
    _write_result(base_path, base)
    _write_result(trained_path, trained)
    _write_result(control_path, control)
    report = compare_results(base_path, trained_path, control_path, n_resamples=40)
    assert report["paired"]["brier"]["mean_diff"] == pytest.approx(-0.8)
    assert report["paired"]["brier"]["p_value"] == pytest.approx(0)
    assert report["n_resamples"] == 40
    text = format_comparison(report)
    assert "brier mean_diff=-0.800000" in text
    assert "p=0.000000" in text
    assert "diff_in_diff brier" in text
    same = compare_results(base_path, base_path, n_resamples=20)
    assert same["paired"]["brier"]["mean_diff"] == pytest.approx(0)
    assert same["paired"]["brier"]["p_value"] == pytest.approx(1)
    mismatched = tmp_path / "other.json"
    _write_result(mismatched, [_forecast("z", 0, 0, 0.1)])
    with pytest.raises(ValueError, match="ids and seeds"):
        compare_results(base_path, mismatched, n_resamples=10)
    relabeled = tmp_path / "relabeled.json"
    _write_result(relabeled, [_forecast(item_id, 0, 1, 0.1) for item_id in ids])
    with pytest.raises(ValueError, match="labels"):
        compare_results(base_path, relabeled, n_resamples=10)


def test_each_instruction_kind_accepts_a_hit_and_rejects_a_miss():
    cases = {
        "include": ("violet", "a violet sky", "a blue sky"),
        "forbid": ("violet", "a blue sky", "a violet sky"),
        "min_words": ("3", "one two three", "one two"),
        "max_words": ("2", "one two", "one two three"),
        "startswith": ("Answer:", "Answer: blue", "blue"),
        "endswith": ("THE END", "done THE END", "THE END."),
        "json_key": ("probability", '{"probability": 0.2}', '{"p": 0.2}'),
        "min_paragraphs": ("2", "one\n\ntwo", "one two"),
        "contains_digit": ("", "year 2024", "year"),
        "no_comma": ("", "no comma here", "yes, comma"),
    }
    assert set(cases) == {
        "include",
        "forbid",
        "min_words",
        "max_words",
        "startswith",
        "endswith",
        "json_key",
        "min_paragraphs",
        "contains_digit",
        "no_comma",
    }
    for kind, (argument, hit, miss) in cases.items():
        assert check_instruction(kind, argument, hit)
        assert not check_instruction(kind, argument, miss)
    items = instruction_items()
    assert len(items) == 150
    assert len({item["id"] for item in items}) == 150


def test_mmlu_and_gsm_grade_the_final_channel_only():
    assert mmlu_correct("because B. <answer>C</answer>", 2)
    assert not mmlu_correct("<answer>A</answer> <answer>B</answer>", "C")
    assert not mmlu_correct("The answer is C", 2)
    assert gsm_correct("work <answer>1,000</answer>", "calculation\n#### 1000")
    assert not gsm_correct("<answer>999</answer>", "#### 1000")
    assert not gsm_correct("the answer is 1000", "#### 1000")


def test_accuracy_difference_is_zero_for_a_tie_and_one_for_a_sweep():
    tied = accuracy_difference([True, False, True], [True, False, True], n_resamples=20)
    assert tied["point"] == pytest.approx(0)
    assert tied["ci95"] == [0, 0]
    sweep = accuracy_difference([False, False, False, False], [True, True, True, True], n_resamples=20)
    assert sweep["point"] == pytest.approx(1)
    assert sweep["ci95"] == [1, 1]
    mixed_base = [False, False, True, True]
    mixed_trained = [True, False, True, False]
    mixed = accuracy_difference(mixed_base, mixed_trained, n_resamples=400, seed=0)
    assert mixed["ci95"][0] <= mixed["point"] <= mixed["ci95"][1]


def test_probe_imports_reports_a_bool_for_each_library():
    found = probe_imports()
    assert found["numpy"]["importable"] is True
    for name in ("lm_eval", "ifeval", "datasets", "transformers", "vllm"):
        assert isinstance(found[name]["importable"], bool)


def test_recipes_keep_the_lora_contract_and_differ_only_by_dataset_and_output():
    main_text = _RECIPE.read_text(encoding="utf-8")
    permuted_text = _PERMUTED.read_text(encoding="utf-8")
    main_lines = [line for line in main_text.splitlines() if not line.startswith("#")]
    permuted_lines = [line for line in permuted_text.splitlines() if not line.startswith("#")]
    assert len(main_lines) == len(permuted_lines)
    diffs = [(left, right) for left, right in zip(main_lines, permuted_lines, strict=True) if left != right]
    assert len(diffs) == 2
    assert all("dataset:" in left or "output_dir:" in left for left, _right in diffs)
    keys = _active(main_text)
    assert set(keys) >= _REQUIRED_KEYS
    assert keys["model_name_or_path"] == "meta-models/Muse-Glimmer-30B"
    assert keys["model_revision"] == "1297fd7dfeac4598948a5d15886968435c81c2b7"
    assert keys["use_liger_kernel"] == "false"
    assert keys["reasoning_effort_field"] == "reasoning_effort"
    assert keys["force_chat_template"] == "true"
    assert keys["use_peft"] == "true"
    assert keys["lora_r"] == "64"
    assert keys["lora_alpha"] == "128"
    assert keys["lora_dropout"] == "0.0"
    assert keys["loss_type"] == "dapo"
    assert keys["kl_beta"] == "0.08"
    assert keys["advantage_method"] == "centered"
    assert keys["use_chunked_grpo_logprobs"] == "true"
    assert keys["adam_beta1"] == "0.80"
    assert keys["adam_epsilon"] == "1.0e-5"
    assert keys["generate_eval_examples"] == "false"
    assert keys["save_only_model"] == "true"
    assert keys["resume_from_checkpoint"] == "true"
    assert not keys["output_dir"].startswith("/")
    permuted_dataset = _active(permuted_text)["dataset"]
    assert keys["dataset"] == "bobzhou0/muse-glimmer-forecasting-train:offline@main"
    assert permuted_dataset != keys["dataset"] and "permuted" in permuted_dataset
    assert _LORA in main_text
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch grpo/offline" in main_text
    assert "-n 1" in main_text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
