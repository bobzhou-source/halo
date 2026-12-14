"""CPU tests for the R7 calibration pairs and the replay probe's metrics."""

import pytest

from forecasting import calibration_rows, generate, prompts, replay_probe


def _count(text):
    return len(text.split())


def _call(call_id, query):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "web_search", "arguments": f'{{"query": "{query}"}}'},
    }


def _episode(final_content="<answer>0.9</answer>", reasoning="Polls say 0.9", forced=False, tool_words=(5, 5, 5)):
    messages = []
    for index, words in enumerate(tool_words):
        call_id = f"call-{index}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": f"Search {index}.",
                "tool_calls": [_call(call_id, index)],
            }
        )
        messages.append({"role": "tool", "tool_call_id": call_id, "name": "web_search", "content": "news " * words})
    if forced:
        messages.append({"role": "user", "content": prompts.FINAL_NUDGE})
    messages.append({"role": "assistant", "content": final_content, "reasoning_content": reasoning})
    return {"messages": messages}


def _item(item_id="q1", label=1, episodes=None):
    return {
        "id": item_id,
        "label": label,
        "messages": [{"role": "system", "content": "forecast"}, {"role": "user", "content": "Will it pass?"}],
        "episodes": episodes or [_episode()],
    }


def test_calibrate_halves_the_logit_keeps_the_side_and_clips():
    assert calibration_rows.calibrate(0.5) == pytest.approx(0.5)
    assert calibration_rows.calibrate(0.9) == pytest.approx(0.75)
    assert calibration_rows.calibrate(0.1) == pytest.approx(0.25)
    assert calibration_rows.calibrate(1.0) == calibration_rows.calibrate(0.995)
    grid = [step / 100 for step in range(101)]
    shrunk = [calibration_rows.calibrate(p) for p in grid]
    assert shrunk == sorted(shrunk)
    assert all((p > 0.5) == (q > 0.5) and abs(q - 0.5) <= abs(p - 0.5) for p, q in zip(grid, shrunk, strict=True))


@pytest.mark.parametrize(
    ("content", "reasoning", "expected"),
    [
        ("<answer>0.9</answer>", "so about 0.9", 0.9),
        (" <answer>0.90</answer>\n", "final: 0.9", 0.9),
        ("<answer>0.9</answer>", "about 0.9, maybe 0.85", None),
        ("I think <answer>0.9</answer>", "0.9", None),
        ("<answer>1.5</answer>", "1.5", None),
        ("<answer>0.9</answer>", "no number here", None),
    ],
)
def test_eligible_answer_needs_a_tag_only_answer_equal_to_the_last_reasoned_number(content, reasoning, expected):
    final = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    assert calibration_rows.eligible_answer(final) == expected


def test_rewarded_completion_differs_only_by_the_calibration_line_and_answer():
    row = calibration_rows.episode_row(_item(), _episode(), _count, 10_000)
    original, rewarded = (completion[-1] for completion in row["completions"])
    assert row["rewards"] == [0.0, 1.0]
    assert {key: value for key, value in rewarded.items() if key != "content"} == {
        key: value for key, value in original.items() if key != "content"
    }
    assert rewarded["content"] == (
        "Calibration check: raw 0.90. My raw estimates run too extreme, so I shrink it: 0.75.\n<answer>0.75</answer>"
    )
    match = calibration_rows.CALIBRATION_LINE.search(rewarded["content"])
    assert (match.group(1), match.group(2)) == ("0.90", "0.75")


def test_retarget_contrasts_the_old_map_line_with_the_new_map_and_drops_unchanged_pairs():
    row = calibration_rows.episode_row(_item(), _episode(), _count, 10_000)
    old = row["completions"][1][-1]
    moved = calibration_rows.retarget_row(row, slope=0.46, intercept=0.55)
    assert moved["rewards"] == [0.0, 1.0]
    assert moved["completions"][0] == [old]
    new = moved["completions"][1][-1]
    assert {k: v for k, v in new.items() if k != "content"} == {k: v for k, v in old.items() if k != "content"}
    assert new["content"].endswith("shrink it: 0.83.\n<answer>0.83</answer>")
    assert calibration_rows.retarget_row(row, slope=0.5, intercept=0.0) is None


def test_prompt_keeps_only_the_latest_whole_exchanges_within_budget_and_the_nudge():
    episode = _episode(forced=True, tool_words=(50, 5, 5))
    question = _item()["messages"]
    history = episode["messages"][:-1]
    budget = sum(_count(calibration_rows.message_text(m)) for m in question + history[2:])
    assert budget < sum(_count(calibration_rows.message_text(m)) for m in question + history)
    prompt = calibration_rows.trimmed_prompt(question, history, _count, budget)
    assert prompt[:2] == question
    kept_calls = [m["tool_calls"][0]["id"] for m in prompt if m.get("tool_calls")]
    assert kept_calls == ["call-1", "call-2"]
    assert prompt[-1]["content"] == prompts.FINAL_NUDGE
    tiny = calibration_rows.trimmed_prompt(question, history, _count, 1)
    assert tiny == [*question, {"role": "user", "content": prompts.FINAL_NUDGE}]


def test_build_holds_out_probe_questions_and_refuses_eval_or_untrained_ids():
    items = [_item(f"q{index}", index % 2) for index in range(10)]
    ids = {item["id"] for item in items}
    rows, probes, stats = calibration_rows.build(items, set(), ids, _count, probe_questions=3)
    assert len(probes) == 3 and len(rows) == 7
    assert not {row["id"] for row in rows} & {probe["id"] for probe in probes}
    assert stats["eligible_rate"] == 1.0
    with pytest.raises(ValueError, match="eval splits"):
        calibration_rows.build(items, {"q3"}, ids, _count)
    with pytest.raises(ValueError, match="outside train"):
        calibration_rows.build(items, set(), ids - {"q3"}, _count)


def test_probe_summary_scores_line_rate_faithfulness_and_map_error():
    def record(content, reasoning="raw 0.9", tool_calls=()):
        return {"content": content, "reasoning_content": reasoning, "tool_calls": list(tool_calls), "label": 1}

    lined = calibration_rows.calibration_text(0.9)
    report = replay_probe.summarize(
        [
            record(lined),
            record(lined, reasoning="raw 0.8"),
            record("<answer>0.9</answer>"),
            record("", tool_calls=[{}]),
        ]
    )
    assert report["line_rate"] == 0.5
    assert report["malformed_rate"] == 0.25
    assert report["raw_faithful_rate"] == 0.5
    assert report["map_mae"] == pytest.approx(0.0, abs=0.005)


def test_real_chat_template_renders_tool_ending_prompts_and_splits_only_the_final_turn():
    try:
        tokenizer = generate.load_tokenizer(generate.MODEL_ID, generate.MODEL_REVISION, generate.CHAT_TEMPLATE)
    except OSError:
        pytest.skip("Muse Glimmer tokenizer is not in the local Hub cache")
    from scripts.training.grpo.offline import render_offline_grpo_row  # noqa: PLC0415  (image-only imports)

    for forced in (False, True):
        row = calibration_rows.episode_row(_item(), _episode(forced=forced), _count, 10_000)
        rendered = render_offline_grpo_row(dict(row), tokenizer, "tools", "reasoning_effort")
        prompt_end = "<|eot|>"
        assert rendered["prompt"].endswith(prompt_end)
        assert ("</tool_output>" in rendered["prompt"][-40:]) is not forced
        original, rewarded = rendered["completions"]
        head = original[: original.index("<answer>")]
        assert rewarded.startswith(head)
        assert rewarded[len(head) :].startswith("Calibration check: raw 0.90.")
        assert original[len(head) :] == "<answer>0.9</answer>" + original[original.index("</answer>") + 9 :]
        assert (
            rewarded.replace(
                "Calibration check: raw 0.90. My raw estimates run too extreme, so I shrink it: 0.75.\n", ""
            ).replace("0.75", "0.9")
            == original
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
