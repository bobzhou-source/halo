"""Thinking-on rollouts: option lines, group selection, and the answer template."""

import hashlib
import json
from pathlib import Path

import pytest
from jinja2 import Environment

from scripts.clinical_framing.framing import EVAL_FRAMINGS, RESPONSE_INSTRUCTION, Example, RenderedPrompt, render
from scripts.clinical_framing.reasoning import (
    CALIBRATION_WEIGHT,
    CORRECT_WEIGHT,
    EFFICIENCY_WEIGHT,
    FAILURE_REWARD,
    GROUNDED_WEIGHT,
    NAME_OVERRIDE_PENALTY,
    REASONING_INSTRUCTION,
    ReplyScore,
    resolve_reasoning_user_text,
)
from scripts.clinical_framing.reasoning_rollouts import (
    SampledReply,
    assemble_reasoning_rollouts,
    classify_group,
    main,
    parse_option_lines,
    rebuild_rendered_prompt,
    select_group_indices,
    select_prompt_rows,
)

_QUOTE = "The trial reported a clear difference."


def test_option_lines_round_trip_rendered_framings():
    three = _example()
    two = _example(
        uid="nli:1",
        dataset="nli4ct_p",
        label_space=("ENTAILMENT", "CONTRADICTION"),
        gold="ENTAILMENT",
        question="Does the premise entail the statement?",
    )
    gold_indices: list[int] = []
    for example in (three, two):
        for framing in (*EVAL_FRAMINGS, "disjoint_polar_random", "neutral_order_swapped"):
            for seed in (0, 4):
                rendered = render(example, framing, seed)
                parsed = parse_option_lines(resolve_reasoning_user_text(rendered.user_text))
                assert parsed == (rendered.letters, rendered.names, rendered.definitions)
                rebuilt = rebuild_rendered_prompt(_pool_row(rendered))
                assert rebuilt.names == rendered.names
                assert rebuilt.definitions == rendered.definitions
                assert rebuilt.letters == rendered.letters
                assert rebuilt.gold_index == rendered.gold_index
                assert rebuilt.user_text == rendered.user_text
                gold_indices.append(rendered.gold_index)
    swapped = render(three, "definition_swapped")
    assert swapped.gold_index == 1
    assert swapped.names == ("YES", "NO", "ABSTAIN")
    assert swapped.definitions[0] != swapped.definitions[1]
    assert 1 in gold_indices

    text = (
        "Context:\nA ratio.\n\n"
        "Question:\nWhich?\n\n"
        "Options:\n"
        "A. [Option 0]: ratio 1:2 decides yes.\n"
        "B. [NO]: no.\n\n"
        f"{RESPONSE_INSTRUCTION}"
    )
    assert parse_option_lines(resolve_reasoning_user_text(text)) == (
        ("A", "B"),
        ("Option 0", "NO"),
        ("ratio 1:2 decides yes.", "no."),
    )
    broken = text.replace("A. [Option 0]:", "A. Option 0:")
    with pytest.raises(ValueError, match="option line"):
        parse_option_lines(broken)

    row = _pool_row(render(three, "canonical"))
    assert row["letters"] == ["A", "B", "C"]
    row["letters"] = "ABC"
    with pytest.raises(ValueError, match="letters"):
        rebuild_rendered_prompt(row)
    row = _pool_row(swapped)
    row["gold_index"] = True
    with pytest.raises(ValueError, match="gold_index"):
        rebuild_rendered_prompt(row)
    row["gold_index"] = 9
    with pytest.raises(ValueError, match="gold_index"):
        rebuild_rendered_prompt(row)


def test_classify_group_names_the_four_kinds():
    assert classify_group(*_pair("tied")) == "tied"
    assert classify_group(*_pair("hard")) == "hard"
    assert classify_group(*_pair("efficiency")) == "efficiency"
    assert classify_group(*_pair("other")) == "other"
    assert classify_group([_score(False, True), _score(False, False)], [1.0, 0.0]) == "hard"
    assert classify_group([_score(True, False), _score(True, False)], [1.0, 0.5]) == "other"
    assert classify_group([_score(True, True), _score(True, True)], [1.0, 1.0]) == "tied"
    assert classify_group([_score(True, True)], [3.0]) == "tied"
    with pytest.raises(ValueError, match="one reward"):
        classify_group([_score(True, True)], [1.0, 0.0])


def test_selection_caps_efficiency_share_and_drops_ties():
    other_and_efficiency = ["other"] * 7 + ["efficiency"] * 20 + ["tied"] * 3
    assert _select(other_and_efficiency, share=0.3, max_groups=0) == list(range(10))
    assert _select(["hard", "hard"] + ["efficiency"] * 10, share=0.3, max_groups=0) == [0, 1]
    assert _select(["efficiency"] * 4, share=0.3, max_groups=0) == []
    assert _select(["efficiency"] * 4, share=1.0, max_groups=0) == [0, 1, 2, 3]
    assert _select(["efficiency"] * 4, share=1.0, max_groups=2) == [0, 1]
    assert _select(["tied", "hard", "tied"], share=1.0, max_groups=0) == [1]
    assert _select(["hard", "efficiency", "other"], share=0.0, max_groups=0) == [0, 2]
    assert _select(other_and_efficiency, share=0.3, max_groups=0) == _select(
        other_and_efficiency, share=0.3, max_groups=0
    )
    with pytest.raises(ValueError, match="efficiency_share"):
        _select(["hard"], share=1.1, max_groups=0)
    with pytest.raises(ValueError, match="max_groups"):
        _select(["hard"], share=0.3, max_groups=-1)


def test_selection_cap_keeps_hard_groups_first():
    mixed = ["efficiency", "other", "hard", "tied", "hard", "other"]
    assert _select(mixed, share=1.0, max_groups=3) == [1, 2, 4]
    assert _select(["other"] * 5 + ["hard"] * 5, share=1.0, max_groups=3) == [5, 6, 7]
    assert _select(["hard"] * 8, share=1.0, max_groups=0) == list(range(8))
    assert _select(["hard"] * 8, share=1.0, max_groups=2) == [0, 1]
    # Five hard, five other, ten efficiency. Share admits every efficiency group; the cap keeps hard, then other.
    capped = ["hard"] * 5 + ["other"] * 5 + ["efficiency"] * 10
    assert _select(capped, share=0.5, max_groups=7) == list(range(7))
    assert 10 not in _select(capped, share=0.5, max_groups=7)


def test_prompt_subset_follows_uid_seed_hash():
    rows = [{"uid": f"item-{index}"} for index in range(12)]

    def expected(seed: int, n: int) -> list[dict[str, str]]:
        ordered = sorted(rows, key=lambda row: hashlib.sha256(f"{row['uid']}:{seed}".encode()).hexdigest())
        return ordered[:n]

    assert select_prompt_rows(rows, 5, 0) == expected(0, 5)
    assert select_prompt_rows(rows, 5, 1) == expected(1, 5)
    assert [row["uid"] for row in expected(0, 12)] != [row["uid"] for row in expected(1, 12)]
    assert select_prompt_rows(rows, 100, 0) == expected(0, 12)
    assert select_prompt_rows(rows, 0, 0) == []
    with pytest.raises(ValueError, match="prompts"):
        select_prompt_rows(rows, -1, 0)
    with pytest.raises(ValueError, match="seed"):
        select_prompt_rows(rows, 1, -1)


def test_assemble_writes_reasoning_rows_and_the_summary():
    hard = render(_example(uid="ex:hard"), "definition_swapped")
    assert hard.gold_index == 1
    assert hard.letters[1] == "B"
    assert hard.names[0] == "YES"
    efficiency = render(_example(uid="ex:eff"), "canonical")
    tied = render(_example(uid="ex:tied"), "canonical")
    correct = _closed("B", _QUOTE, "1.00")
    override = _closed("A", "none", "0.90")
    kept_right = _closed("A", _QUOTE, "1.00")
    rows, summary = assemble_reasoning_rollouts(
        [hard, efficiency, tied],
        [
            [SampledReply(correct, 10, False), SampledReply(override, 30, False)],
            [SampledReply(kept_right, 4, False), SampledReply(kept_right, 8, False)],
            [SampledReply("looping without a close", 100, False), SampledReply("cut off", 100, True)],
        ],
        efficiency_share=1.0,
        max_groups=0,
        generation_seconds=4.0,
        output_tokens=120,
        n_pool=3,
    )
    top = CORRECT_WEIGHT + GROUNDED_WEIGHT + EFFICIENCY_WEIGHT
    long_top = CORRECT_WEIGHT + GROUNDED_WEIGHT
    override_reward = -(CALIBRATION_WEIGHT * (0.9**2)) - NAME_OVERRIDE_PENALTY
    expected = [top, override_reward, top, long_top, FAILURE_REWARD, FAILURE_REWARD]
    assert len(rows) == 2
    assert set(rows[0]) == {"prompt", "completions", "rewards", "uid", "dataset", "framing", "kind"}
    assert rows[0]["prompt"] == [{"role": "user", "content": resolve_reasoning_user_text(hard.user_text)}]
    assert rows[0]["prompt"][0]["content"].endswith(REASONING_INSTRUCTION)
    assert RESPONSE_INSTRUCTION not in rows[0]["prompt"][0]["content"]
    assert rows[0]["completions"] == [
        [{"role": "assistant", "content": correct}],
        [{"role": "assistant", "content": override}],
    ]
    assert rows[0]["rewards"] == pytest.approx([top, override_reward])
    assert rows[0]["uid"] == "ex:hard"
    assert rows[0]["dataset"] == hard.dataset
    assert rows[0]["framing"] == "definition_swapped"
    assert rows[0]["kind"] == "hard"
    assert rows[1]["kind"] == "efficiency"
    assert rows[1]["framing"] == "canonical"
    assert rows[1]["rewards"] == pytest.approx([top, long_top])
    assert rows[1]["rewards"][0] > rows[1]["rewards"][1]
    assert "ex:tied" not in {row["uid"] for row in rows}
    json.dumps(rows[0])
    json.dumps(summary)
    assert summary["n_pool"] == 3
    assert summary["n_prompts"] == 3
    assert summary["n_replies"] == 6
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["grounded_rate"] == pytest.approx(0.5)
    assert summary["failure_rate"] == pytest.approx(2 / 6)
    assert summary["truncation_rate"] == pytest.approx(1 / 6)
    assert summary["name_override_rate"] == pytest.approx(1 / 6)
    assert summary["failure_rate"] != summary["truncation_rate"]
    assert summary["think_tokens"]["all"] == pytest.approx({"mean": 42.0, "p50": 20.0, "p95": 100.0})
    assert summary["think_tokens"]["correct"]["mean"] == pytest.approx((10 + 4 + 8) / 3)
    assert summary["think_tokens"]["correct"]["p50"] == pytest.approx(8.0)
    assert summary["think_tokens"]["correct"]["p95"] == pytest.approx(9.8)
    assert summary["reward"]["mean"] == pytest.approx(sum(expected) / len(expected))
    assert summary["reward"]["min"] == pytest.approx(min(expected))
    assert summary["reward"]["max"] == pytest.approx(max(expected))
    assert summary["kinds"] == {"hard": 1, "efficiency": 1, "other": 0, "tied": 1}
    assert summary["kept"] == {"hard": 1, "efficiency": 1, "other": 0, "total": 2}
    assert summary["output_tokens"] == 120
    assert summary["generation_seconds"] == 4.0
    assert summary["output_tokens_per_second"] == pytest.approx(30.0)


def test_thinking_template_matches_the_stock_prompt_and_splits_the_completion():
    content = "Context:\nA < B.\n\nQuestion:\nWhich?\n\nOptions:\nA. [YES]: yes.\n"
    reply = 'because A < B\n</think>\nEvidence: "A < B."\nConfidence: 0.50\nAnswer: A'
    prompt = _render([{"role": "user", "content": content}])
    expected = (
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n" + content + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
    )
    assert prompt == expected
    full = _render([{"role": "user", "content": content}, {"role": "assistant", "content": reply}])
    assert full.startswith(prompt)
    assert full[len(prompt) :] == reply + "<|im_end|>\n"
    with pytest.raises(ValueError, match="only system, user and assistant"):
        _render([{"role": "user", "content": content}, {"role": "tool", "content": "x"}])


def test_main_writes_an_empty_pool_without_a_model_and_refuses_the_repository(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    pool = data / "grpo_pool.jsonl"
    pool.write_text("", encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    main(["--data", str(data), "--model", "unused", "--out", str(out), "--seed", "3", "--prompts", "0"])
    assert out.read_text(encoding="utf-8") == ""
    summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["n_pool"] == 0
    assert summary["n_prompts"] == 0
    assert summary["n_replies"] == 0
    assert summary["accuracy"] is None
    assert summary["think_tokens"]["all"]["p95"] is None
    assert summary["think_tokens"]["correct"]["mean"] is None
    assert summary["reward"]["mean"] is None
    assert summary["kinds"] == {"hard": 0, "efficiency": 0, "other": 0, "tied": 0}
    assert summary["kept"] == {"hard": 0, "efficiency": 0, "other": 0, "total": 0}
    assert summary["output_tokens_per_second"] is None
    assert summary["model"] == "unused"
    assert summary["seed"] == 3
    assert summary["prompt_limit"] == 0
    assert isinstance(summary["wall_seconds"], float)
    assert summary["wall_seconds"] >= 0.0

    pool.write_text(
        json.dumps(
            {
                "uid": "u",
                "dataset": "d",
                "framing": "canonical",
                "messages": [{"role": "user", "content": "not a prompt"}],
                "letters": ["A"],
                "gold_index": 0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    skipped = tmp_path / "skipped.jsonl"
    main(["--data", str(data), "--model", "unused", "--out", str(skipped), "--prompts", "0"])
    assert skipped.read_text(encoding="utf-8") == ""
    assert json.loads(skipped.with_suffix(".summary.json").read_text(encoding="utf-8"))["n_pool"] == 1

    broken = _pool_row(render(_example(), "canonical"))
    broken["messages"][0]["content"] = broken["messages"][0]["content"].replace("A. [YES]:", "A. YES:")
    pool.write_text(json.dumps(broken) + "\n", encoding="utf-8")
    bad = tmp_path / "bad.jsonl"
    with pytest.raises(ValueError, match="option line"):
        main(["--data", str(data), "--model", "unused", "--out", str(bad)])
    assert not bad.exists()
    assert not bad.with_suffix(".summary.json").exists()

    pool.write_text('{"uid":"x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dataset"):
        main(["--data", str(data), "--model", "unused", "--out", str(tmp_path / "missing.jsonl")])
    missing = tmp_path / "no-pool"
    missing.mkdir()
    with pytest.raises(FileNotFoundError, match="grpo pool"):
        main(["--data", str(missing), "--model", "unused", "--out", str(tmp_path / "absent.jsonl")])

    repo_out = Path(__file__).resolve().parents[3] / "clinical-framing-reasoning-should-not-write.jsonl"
    try:
        with pytest.raises(ValueError, match="repository"):
            main(["--data", str(data), "--model", "unused", "--out", str(repo_out)])
        assert not repo_out.exists()
        assert not repo_out.with_suffix(".summary.json").exists()
    finally:
        if repo_out.exists():
            repo_out.unlink()
        summary_path = repo_out.with_suffix(".summary.json")
        if summary_path.exists():
            summary_path.unlink()


def _example(**overrides: object) -> Example:
    fields: dict[str, object] = {
        "uid": "ex:1",
        "dataset": "pqa_artificial",
        "split": "train",
        "item_id": "1",
        "cond": "C",
        "question": "Does the treatment help?",
        "context": _QUOTE,
        "label_space": ("YES", "NO", "ABSTAIN"),
        "gold": "YES",
        "eligible": True,
        "cluster_id": "pubid:1",
        "meta": {},
    }
    fields.update(overrides)
    return Example(**fields)  # type: ignore[arg-type]


def _pool_row(rendered: RenderedPrompt) -> dict[str, object]:
    return {
        "uid": rendered.uid,
        "dataset": rendered.dataset,
        "framing": rendered.framing,
        "messages": [{"role": "user", "content": rendered.user_text}],
        "letters": list(rendered.letters),
        "gold_index": rendered.gold_index,
    }


def _score(correct: bool, grounded: bool) -> ReplyScore:
    return ReplyScore(
        primary=0.0,
        failed=False,
        correct=correct,
        grounded=grounded,
        name_override=False,
        top_tier=correct and grounded,
    )


def _pair(kind: str) -> tuple[list[ReplyScore], list[float]]:
    if kind == "tied":
        return [_score(True, True), _score(False, False)], [1.0, 1.0]
    if kind == "hard":
        return [_score(True, True), _score(False, False)], [1.0, 0.0]
    if kind == "efficiency":
        return [_score(True, True), _score(True, True)], [1.0, 0.0]
    if kind == "other":
        return [_score(False, False), _score(False, False)], [1.0, 0.0]
    raise AssertionError(kind)


def _select(kinds: list[str], *, share: float, max_groups: int) -> list[int]:
    scores = []
    rewards = []
    for kind in kinds:
        group_scores, group_rewards = _pair(kind)
        scores.append(group_scores)
        rewards.append(group_rewards)
    return select_group_indices(scores, rewards, efficiency_share=share, max_groups=max_groups)


def _closed(letter: str, evidence: str, confidence: str) -> str:
    return f'The context settles it.\n</think>\nEvidence: "{evidence}"\nConfidence: {confidence}\nAnswer: {letter}\n'


def _render(messages: list[dict[str, str]]) -> str:
    source = (
        Path(__file__).resolve().parents[3] / "jinja-templates/nemotron-h/nemotron-3.5-lightning-thinking-answer.jinja"
    ).read_text(encoding="utf-8")

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    environment = Environment()
    environment.globals["raise_exception"] = raise_exception
    return environment.from_string(source).render(messages=messages)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
