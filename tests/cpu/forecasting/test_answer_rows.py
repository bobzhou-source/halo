"""CPU tests for the answer-rich rows: tool histories, rewards, kept groups and the audit gates."""

import json
import re

import pytest

from forecasting import agent, answer_rows, prompts, rewards, search_env

_DOCS = [
    {
        "doc_id": f"D{index}",
        "title": f"Senate vote news {index}",
        "published_date": f"2026-01-0{index}",
        "text": "The Senate vote on the budget bill is set for next week.",
    }
    for index in range(1, 6)
]


def _row(item_id, due="2026-02-01"):
    return {"id": item_id, "question": "Will the Senate pass the budget bill?", "forecast_due_date": due}


def _episode(content, tool_calls=0, forced=False, reasoning="r", prompt_tokens=100):
    messages = [{"role": "assistant", "content": content, "reasoning_content": reasoning}]
    if tool_calls:
        messages[0:0] = [{"role": "assistant", "content": "", "tool_calls": [{"id": "call_4"}]}]
    if forced:
        messages.insert(-1 if tool_calls else 0, {"role": "user", "content": prompts.FINAL_NUDGE})
    return {
        "content": content,
        "tool_calls": tool_calls,
        "forced": forced,
        "turns": [{"prompt_tokens": prompt_tokens}],
        "messages": messages,
    }


def _item(kind, episodes, label=1, calls=3, item_id=None, source="kalshi"):
    item_id = item_id or kind
    return {
        **_row(item_id),
        "label": label,
        "source": source,
        "kind": kind,
        "calls": calls,
        "messages": [{"role": "user", "content": item_id}],
        "episodes": episodes,
        "thin": False,
        "resolution_date": "2026-02-03",
    }


def test_prefix_opens_only_ids_the_search_returned_and_matches_the_tool_schema():
    archive = search_env.SearchArchive(_DOCS)
    ids = [f"q{index}" for index in range(60)]
    prefixes = [answer_rows.tool_prefix(_row(item_id), archive) for item_id in ids]
    full = [prefix for prefix in prefixes if not prefix["thin"]]
    assert full and len(full) < len(prefixes)
    for prefix in full:
        listed = set(re.findall(r"^\d+\. \[(\w+)\]", prefix["messages"][1]["content"], re.MULTILINE))
        opened = [json.loads(call["function"]["arguments"])["doc_id"] for call in prefix["messages"][2]["tool_calls"]]
        assert set(opened) <= listed and len(opened) == prefix["opened"] in (2, 3)
        replies = [message for message in prefix["messages"] if message["role"] == "tool"]
        calls = [
            call for message in prefix["messages"] if message["role"] == "assistant" for call in message["tool_calls"]
        ]
        assert [reply["tool_call_id"] for reply in replies] == [call["id"] for call in calls]
        assert prefix["calls"] == len(calls)
    assert all(len(prefix["messages"]) == 2 for prefix in prefixes if prefix["thin"])


def test_prospective_mix_budgets_and_prompts():
    rows = [
        {**_row(f"q{index}"), "docs": _DOCS if index < 20 else [], "source": "polymarket", "label": index % 2}
        for index in range(25)
    ]
    items = answer_rows.build_items(rows, None)
    voluntary_ids = {item["id"] for item in items if item["kind"] == "voluntary"}
    assert len(voluntary_ids) == 5
    assert voluntary_ids == {
        item["id"] for item in answer_rows.build_items(rows[::-1], None) if item["kind"] == "voluntary"
    }
    for row, item in zip(rows, items, strict=True):
        assert item["source"] == "polymarket"
        assert item["messages"][:2] == prompts.build_search_messages(row, search_env.MAX_TOOL_TURNS)
        if item["kind"] == "voluntary":
            assert item["opened"] >= 2
            assert item["budget"] == {"tool_turns": 1, "calls": agent.MAX_CALLS - item["calls"]}
        else:
            assert item["budget"] == {"tool_turns": 0, "calls": 0}
    with pytest.raises(ValueError, match="20% voluntary mix"):
        answer_rows.build_items(rows[-5:], None)


def test_forced_rewards_carry_no_forced_or_call_cost_and_voluntary_rewards_do():
    forced = _item("forced", [_episode("<answer>0.8</answer>", forced=True)], calls=4)
    assert answer_rows.item_rewards(forced, 1) == [rewards.search_reward(0.8, 1, forced=False, total_calls=0)]
    voluntary = _item(
        "voluntary", [_episode("<answer>0.8</answer>"), _episode("<answer>0.8</answer>", tool_calls=2, forced=True)]
    )
    stop, search_on = answer_rows.item_rewards(voluntary, 1)
    assert stop == rewards.search_reward(0.8, 1, forced=False, total_calls=3)
    assert search_on == pytest.approx(stop - 0.15 - 2 * 0.03)


def test_voluntary_group_that_never_answers_is_left_out_of_both_grpo_arms():
    items = [
        _item("forced", [_episode("<answer>0.6</answer>", forced=True)] * 2, label=1),
        _item("voluntary", [_episode("<answer>0.3</answer>", tool_calls=1, forced=True)] * 2, label=0),
        _item("voluntary", [_episode("<answer>0.3</answer>"), _episode("x", tool_calls=1, forced=True)], label=0),
    ]
    main = answer_rows.training_rows(items)
    assert len(main) == len(answer_rows.training_rows(items, 0)) == 2
    assert main[0]["prompt"][-1] == {"role": "user", "content": prompts.FINAL_NUDGE}
    assert main[1]["prompt"] == items[-1]["messages"]
    assert "tool_calls" in main[1]["completions"][1][0]


def test_sft_balances_each_source_prefers_voluntary_and_uses_the_best_valid_immediate_answer():
    items = [
        _item(
            "voluntary",
            [
                _episode("<answer>0.96</answer>", tool_calls=1, forced=True),
                _episode("<answer>0.95</answer>", reasoning=" "),
                _episode("<answer>0.60</answer>"),
                _episode("<answer>0.75</answer>"),
                _episode("<answer>0.02</answer>"),
                _episode("Prior: 0.7"),
            ],
            item_id="a-yes-auto",
        ),
        _item("forced", [_episode("<answer>0.95</answer>", forced=True)], item_id="a-yes-forced"),
        _item("forced", [_episode("<answer>0.20</answer>", forced=True)], label=0, item_id="a-no"),
        _item("forced", [_episode("<answer>0.85</answer>", forced=True)], source="manifold", item_id="b-yes"),
        _item("forced", [_episode("<answer>0.20</answer>", forced=True)], label=0, source="manifold", item_id="b-no"),
        _item(
            "forced",
            [_episode("<answer>0.30</answer>", forced=True)],
            label=0,
            source="manifold",
            item_id="b-no-later",
        ),
        _item(
            "forced", [_episode("<answer>0.10</answer>", forced=True)], label=0, source="polymarket", item_id="c-no"
        ),
    ]
    messages = {row["messages"][0]["content"]: row["messages"][1:] for row in answer_rows.sft_rows(items)}
    assert set(messages) == {"a-yes-auto", "a-no", "b-yes", "b-no"}
    assert messages["a-yes-auto"] == [
        {"role": "assistant", "content": "<answer>0.75</answer>", "reasoning_content": "r"}
    ]
    assert messages["a-no"][0] == {"role": "user", "content": prompts.FINAL_NUDGE}


def _audit(items, train=None, max_prompt_tokens=0):
    dev = [{**_row("dev"), "resolution_date": "2026-03-01"}]
    fresh = [{"id": "fresh", "question": "Will the polar bear find a partner?", "resolution_date": "2026-04-01"}]
    return answer_rows.audit(
        items,
        answer_rows.training_rows(items, max_prompt_tokens=max_prompt_tokens),
        items if train is None else train,
        dev,
        fresh,
        0.5,
        max_prompt_tokens,
    )


@pytest.mark.parametrize(("blank", "fails"), [(0, False), (1, True)])
def test_audit_reasoning_must_strictly_exceed_ninety_five_percent(blank, fails):
    items = [
        _item(
            "forced",
            [_episode("<answer>0.02</answer>", reasoning=" " if index < blank else "r")],
            label=index % 2,
            item_id=f"item-{index}",
        )
        for index in range(20)
    ]
    report = _audit(items)
    assert report["reasoning_rate"] == (20 - blank) / 20
    assert any(failure.startswith("reasoning_rate=") for failure in report["failures"]) == fails


def test_audit_detects_source_skew_after_prompt_filtering_despite_balanced_totals():
    items = [
        _item(
            "forced",
            [_episode("<answer>0.02</answer>", prompt_tokens=tokens)],
            label=label,
            item_id=f"{source}-{label}",
            source=source,
        )
        for source, label, tokens in [("a", 0, 100), ("a", 1, 101), ("b", 0, 101), ("b", 1, 100)]
    ]
    report = _audit(items, max_prompt_tokens=100)
    assert report["train_y_mean"] == 0.5
    assert report["train_y_mean_by_source"] == {"a": 0.5, "b": 0.5}
    assert report["kept_y_mean_by_source"] == {"a": 0.0, "b": 1.0}
    assert any(failure.startswith("kept_y_mean_by_source[a]") for failure in report["failures"])
    assert any(failure.startswith("kept_y_mean_by_source[b]") for failure in report["failures"])


def test_audit_checks_inclusive_per_source_label_bounds_even_when_global_mean_is_balanced():
    items = [
        _item(
            "forced",
            [_episode("<answer>0.02</answer>")],
            label=int(index < positives),
            item_id=f"{source}-{index}",
            source=source,
        )
        for source, positives in [("a", 12), ("b", 13), ("c", 11), ("d", 14)]
        for index in range(25)
    ]
    report = _audit(items)
    assert report["train_y_mean"] == 0.5
    source_failures = [failure.split("=")[0] for failure in report["failures"] if "y_mean_by_source" in failure]
    assert source_failures == [
        "train_y_mean_by_source[c]",
        "train_y_mean_by_source[d]",
        "kept_y_mean_by_source[c]",
        "kept_y_mean_by_source[d]",
    ]


def test_audit_requires_sampled_ids_and_metadata_to_match_the_explicit_train_cohort():
    train = [
        _item("forced", [_episode("<answer>0.02</answer>")], label=label, item_id=item_id)
        for label, item_id in [(0, "match"), (1, "old-label"), (0, "old-source"), (1, "missing")]
    ]
    items = [
        train[0],
        {**train[1], "label": 0},
        {**train[2], "source": "polymarket"},
        {**train[3], "id": "unexpected"},
    ]
    report = _audit(items, train)
    assert report["sampled_provenance"]["missing_ids"] == ["missing"]
    assert report["sampled_provenance"]["unexpected_ids"] == ["unexpected"]
    assert report["sampled_provenance"]["mismatched_ids"] == ["old-label", "old-source"]
    assert any(failure.startswith("sampled provenance:") for failure in report["failures"])
    assert not any(failure.startswith("sampled provenance:") for failure in _audit(train[:2])["failures"])


def test_leaked_dates_flags_an_article_on_the_due_date():
    clean = {
        "id": "a",
        "forecast_due_date": "2026-02-01",
        "messages": [{"role": "tool", "content": "1. [N1] 2026-01-31 | t\n   s"}],
    }
    leak = {
        "id": "b",
        "forecast_due_date": "2026-02-01",
        "messages": [{"role": "tool", "content": "[N2] t\nPublished: 2026-02-01\n\nx"}],
    }
    continuation_leak = {**clean, "id": "c", "episodes": [{"messages": leak["messages"]}]}
    assert answer_rows.leaked_dates([clean, leak, continuation_leak]) == ["b", "c"]


def test_audit_does_not_credit_malformed_non_tool_turns_as_answers():
    items = [
        _item("forced", [_episode("<answer>0.02</answer>")], label=0, item_id="valid"),
        _item("forced", [_episode("I cannot forecast.")], label=1, item_id="malformed"),
    ]
    report = _audit(items)
    assert report["answer_completion_rate"] == 0.5
    assert any(failure.startswith("answer_completion_rate=") for failure in report["failures"])


def test_hi_wrong_counts_confident_misses_only():
    assert answer_rows.hi_wrong_rate([0.9, 0.1, 0.9, None], [0, 1, 1, 0]) == 0.5
