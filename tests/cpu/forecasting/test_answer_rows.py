"""CPU tests for on-policy full-trajectory rows and their pre-training audit."""

from collections import Counter

import pytest

from forecasting import agent, answer_rows, prompts, rewards, search_env

_DUE = "2026-02-01"
_DATED_HIT = "[N1] 2026-01-31 | Senate hearing — The bill advances."


def _row(item_id, label, source="kalshi"):
    return {
        "id": item_id,
        "label": label,
        "source": source,
        "question": "Will the Senate pass the budget bill?",
        "forecast_due_date": _DUE,
        "resolution_date": "2026-02-03",
    }


def _episode(content, *, search_turns=(), forced=False, prompt_tokens=100, answer_reasoning_tokens=300):
    messages = []
    calls = 0
    for outputs in search_turns:
        tool_calls = []
        replies = []
        for output in outputs:
            calls += 1
            call_id = f"call-{calls}"
            tool_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "web_search", "arguments": '{"query": "budget bill"}'},
                }
            )
            replies.append({"role": "tool", "tool_call_id": call_id, "name": "web_search", "content": output})
        messages.append(
            {"role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": tool_calls}
        )
        messages.extend(replies)
    if forced:
        messages.append({"role": "user", "content": prompts.FINAL_NUDGE})
    reasoning = "The vote count supports this probability."
    messages.append({"role": "assistant", "content": content, "reasoning_content": reasoning})
    return {
        "content": content,
        "reasoning_content": reasoning,
        "reasoning_tokens": 100 * len(search_turns) + answer_reasoning_tokens,
        "answer_reasoning_tokens": answer_reasoning_tokens,
        "tool_calls": calls,
        "forced": forced,
        "stop": "turns" if forced else "voluntary",
        "context_tokens": 1000 * (len(search_turns) + 1),
        "turns": [{"prompt_tokens": prompt_tokens}] * (len(search_turns) + 1),
        "messages": messages,
    }


def _item(item_id, label, episodes, *, source="kalshi"):
    return {
        **_row(item_id, label, source),
        "messages": [{"role": "system", "content": "forecast"}, {"role": "user", "content": item_id}],
        "budget": {"tool_turns": search_env.MAX_TOOL_TURNS, "calls": agent.MAX_CALLS},
        "episodes": episodes,
    }


def _source_labels(items):
    return Counter((item["source"], item["label"]) for item in items)


def test_select_cohort_is_balanced_per_source_and_stable_under_reordering_and_exclusion():
    rows = [
        _row(f"{source}-{label}-{index}", label, source)
        for source, label in [("a", 0), ("a", 1), ("b", 0), ("b", 1)]
        for index in range(6)
    ]
    chosen = answer_rows.select_cohort(rows, 10, set(), "pilot")
    excluded = {chosen[0]["id"], chosen[-1]["id"]}
    revised = answer_rows.select_cohort(rows, 10, excluded, "pilot")
    assert revised == answer_rows.select_cohort(rows[::-1], 10, excluded, "pilot")
    assert _source_labels(revised) == {("a", 0): 3, ("a", 1): 3, ("b", 0): 2, ("b", 1): 2}
    revised_ids = {row["id"] for row in revised}
    assert len(revised_ids) == 10 and not revised_ids & excluded
    assert {row["id"] for row in chosen} - excluded <= revised_ids


def test_question_items_start_each_episode_at_the_question_under_the_safety_ceilings():
    rows = [_row(name, label) for name, label in [("first", 1), ("second", 0)]]
    items = answer_rows.question_items(rows)
    assert [item["label"] for item in items] == [1, 0]
    for row, item in zip(rows, items, strict=True):
        assert item["messages"] == prompts.build_search_messages(row, prompts.training_variant(row["id"]))
        assert item["budget"] == {"tool_turns": search_env.MAX_TOOL_TURNS, "calls": agent.MAX_CALLS}


def test_kept_items_balance_each_source_after_filtering_long_groups():
    direct = _episode("<answer>0.6</answer>", prompt_tokens=100)
    long = _episode("<answer>0.2</answer>", prompt_tokens=101)
    search = _episode("<answer>0.5</answer>", search_turns=((_DATED_HIT,),))
    items = [
        _item("yes-a1", 1, [direct], source="a"),
        _item("yes-a2", 1, [direct], source="a"),
        _item("no-a", 0, [direct], source="a"),
        _item("long-a", 0, [long], source="a"),
        _item("yes-b", 1, [search, direct], source="b"),
        _item("no-b1", 0, [direct], source="b"),
        _item("no-b2", 0, [direct], source="b"),
        _item("search-b", 1, [search], source="b"),
    ]
    kept = answer_rows.kept_items(items, max_prompt_tokens=100)
    ids = {item["id"] for item in kept}
    assert _source_labels(kept) == {("a", 0): 1, ("a", 1): 1, ("b", 0): 2, ("b", 1): 2}
    assert {"no-a", "yes-b", "search-b"} <= ids
    assert "long-a" not in ids
    assert answer_rows.kept_items(items[::-1], max_prompt_tokens=100) == kept[::-1]


def test_training_rows_complete_each_question_with_whole_episodes_and_permute_only_outcomes():
    searched = [
        _episode(f"<answer>{p}</answer>", search_turns=((_DATED_HIT,),) * turns, forced=forced)
        for p, turns, forced in ((0.8, 1, False), (0.2, 9, True))
    ]
    direct = _episode("<answer>0.8</answer>")
    items = [_item("yes", 1, searched), _item("no", 0, [direct, searched[1]])]
    main = answer_rows.training_rows(items)
    shuffled = answer_rows.training_rows(items, shuffle_outcomes_seed=1)
    assert [row["prompt"] for row in main] == [item["messages"] for item in items]
    assert main[0]["completions"] == [episode["messages"] for episode in searched]
    assert main[1]["completions"] == [direct["messages"], searched[1]["messages"]]
    assert main[0]["completions"][1][-3]["role"] == "tool" and main[0]["completions"][1][-2]["role"] == "user"
    for rows, labels in [(main, (1, 0)), (shuffled, (0, 1))]:
        assert rows[0]["rewards"] == [
            rewards.search_reward(0.8, labels[0], forced=False, total_calls=1),
            rewards.search_reward(0.2, labels[0], forced=True, total_calls=9),
        ]
        assert rows[1]["rewards"] == [
            rewards.search_reward(0.8, labels[1], forced=False, total_calls=0),
            rewards.search_reward(0.2, labels[1], forced=True, total_calls=9),
        ]
    assert [{**row, "rewards": permuted["rewards"]} for row, permuted in zip(main, shuffled, strict=True)] == shuffled


def test_leaked_dates_checks_both_tool_formats_in_every_episode():
    search = {"role": "tool", "content": f"{_DATED_HIT}\n[N2] {_DUE} | Outcome — It passed."}
    fetch = {"role": "tool", "content": "[N3] Outcome\nPublished: 2026-02-02\n\nIt passed."}
    clean_episode = {"messages": [{"role": "tool", "content": _DATED_HIT}]}
    clean = {**_row("clean", 0), "episodes": [clean_episode, clean_episode]}
    search_leak = {**clean, "id": "search-leak", "episodes": [clean_episode, {"messages": [search]}]}
    fetch_leak = {**clean, "id": "fetch-leak", "episodes": [{"messages": [fetch]}]}
    quoted = {**clean, "id": "quoted", "episodes": [{"messages": [{**fetch, "role": "assistant"}]}]}
    assert answer_rows.leaked_dates([clean, search_leak, fetch_leak, quoted]) == ["search-leak", "fetch-leak"]


def _audit(items, *, train=None, max_prompt_tokens=0):
    dev = [{**_row("dev", 0), "resolution_date": "2026-03-01"}]
    fresh = [{"id": "fresh", "question": "Will the polar bear find a partner?", "resolution_date": "2026-04-01"}]
    rows = answer_rows.training_rows(items, max_prompt_tokens=max_prompt_tokens)
    return answer_rows.audit(items, rows, items if train is None else train, dev, fresh, 0.5, max_prompt_tokens)


def test_audit_reports_stops_low_answer_rate_short_reasoning_and_future_pages():
    good = _episode("<answer>0.8</answer>")
    forced = _episode("<answer>0.4</answer>", search_turns=((_DATED_HIT,),) * 2, forced=True)
    report = _audit([_item("yes", 1, [good, forced]), _item("no", 0, [good, good])])
    assert report["failures"] == []
    assert report["voluntary_stop_rate"] == 0.75 and report["stops"] == {"voluntary": 3, "turns": 1}
    assert report["turns_mean"] == 1.5 and report["tool_calls_mean"] == 0.5
    short = _episode("<answer>0.8</answer>", answer_reasoning_tokens=100)
    malformed = _episode("I cannot forecast.", answer_reasoning_tokens=100)
    late = f"[N2] {_DUE} | Result — The bill passed."
    searched = _episode("<answer>0.3</answer>", search_turns=((late,),), answer_reasoning_tokens=200)
    report = _audit([_item("yes", 1, [short]), _item("no", 0, [malformed, searched])])
    assert report["answer_rate"] == pytest.approx(2 / 3)
    assert report["reasoning_tokens_mean"] == pytest.approx(400 / 3)
    assert report["leaked_episodes"] == ["no"]
    assert report["failures"] == [
        "answer_rate=0.6667 below 0.85",
        "reasoning_tokens_mean=133 below 250",
        "1 episodes show a page dated on or after the due date",
    ]


def test_audit_refuses_a_source_that_loses_one_label_to_prompt_filtering():
    good = _episode("<answer>0.8</answer>")
    long = _episode("<answer>0.8</answer>", prompt_tokens=101)
    items = [
        _item("a-yes", 1, [good], source="a"),
        _item("a-no", 0, [good], source="a"),
        _item("b-yes", 1, [good], source="b"),
        _item("b-no", 0, [long], source="b"),
    ]
    report = _audit(items, max_prompt_tokens=100)
    assert report["kept_y_mean_by_source"] == {"a": 0.5}
    assert report["failures"] == ["source b has no surviving items"]


def test_audit_refuses_imbalanced_output_from_the_group_filter(monkeypatch):
    good = _episode("<answer>0.8</answer>")
    items = [_item("yes-1", 1, [good]), _item("yes-2", 1, [good]), _item("no", 0, [good])]
    # Inject skew at the filter boundary; the real filter cannot emit an imbalanced source.
    monkeypatch.setattr(answer_rows, "kept_items", lambda items, _max_prompt_tokens: items)
    report = _audit(items)
    assert report["failures"] == ["kept_y_mean_by_source[kalshi]=0.6667 outside [0.48, 0.52]"]


def test_audit_rejects_mislabeled_and_out_of_cohort_sampled_questions():
    good = _episode("<answer>0.8</answer>")
    train = [_row("yes", 1), _row("no", 0), _row("unselected", 0)]
    items = [_item("yes", 0, [good]), _item("no", 0, [good]), _item("unexpected", 1, [good])]
    report = _audit(items, train=train)
    assert report["mismatched_ids"] == ["unexpected", "yes"]
    assert report["failures"] == ["2 sampled items do not match one train row"]


def test_hi_wrong_counts_confident_misses_only():
    assert answer_rows.hi_wrong_rate([0.9, 0.1, 0.9, None], [0, 1, 1, 0]) == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
