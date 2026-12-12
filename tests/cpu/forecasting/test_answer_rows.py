"""CPU tests for on-policy answer rows and their pre-training audit."""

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
        "turns": [{"prompt_tokens": prompt_tokens}],
        "messages": messages,
    }


def _item(item_id, label, episodes, *, source="kalshi", kind="voluntary", calls=3):
    return {
        **_row(item_id, label, source),
        "kind": kind,
        "calls": calls,
        "pilot_reasoning_tokens": 450,
        "messages": [{"role": "user", "content": item_id}, {"role": "tool", "content": _DATED_HIT}],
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


def test_answer_items_cut_after_the_last_dated_history_and_preserve_remaining_budget():
    content = "<answer>0.7</answer>"
    empty = 'No page matched "budget bill".'
    pilots = answer_rows.pilot_items(
        [_row(name, label) for name, label in [("forced", 1), ("voluntary", 0), ("empty", 1), ("no-call", 0)]]
    )
    episodes = [
        _episode(content, search_turns=((_DATED_HIT,),) * search_env.MAX_TOOL_TURNS, forced=True),
        _episode(content, search_turns=((_DATED_HIT, empty), (empty,))),
        _episode(content, search_turns=((empty,),)),
        _episode(content),
    ]
    for pilot, episode in zip(pilots, episodes, strict=True):
        pilot["episodes"] = [episode]
    forced, voluntary = answer_rows.answer_items(pilots)
    assert (forced["id"], forced["kind"], forced["calls"]) == ("forced", "forced", 4)
    assert forced["budget"] == {"tool_turns": 0, "calls": 0}
    assert forced["messages"] == pilots[0]["messages"] + episodes[0]["messages"][:-2]
    assert (voluntary["id"], voluntary["kind"], voluntary["calls"]) == ("voluntary", "voluntary", 3)
    assert voluntary["budget"] == {"tool_turns": search_env.MAX_TOOL_TURNS - 2, "calls": agent.MAX_CALLS - 3}
    assert voluntary["messages"] == pilots[1]["messages"] + episodes[1]["messages"][:-1]
    assert voluntary["messages"][-1]["content"] == empty
    assert voluntary["pilot_reasoning_tokens"] == 500


def test_kept_items_balance_each_source_after_filtering_long_and_all_search_groups():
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
    assert _source_labels(kept) == {("a", 0): 1, ("a", 1): 1, ("b", 0): 1, ("b", 1): 1}
    assert {"no-a", "yes-b"} <= ids
    assert not {"long-a", "search-b"} & ids
    assert answer_rows.kept_items(items[::-1], max_prompt_tokens=100) == kept[::-1]


def test_training_rows_permute_only_outcomes_and_keep_the_first_assistant_turn():
    forced = [_episode(f"<answer>{p}</answer>", forced=True) for p in (0.8, 0.2)]
    direct = _episode("<answer>0.8</answer>")
    continued = _episode("<answer>0.2</answer>", search_turns=((_DATED_HIT, _DATED_HIT),), forced=True)
    items = [
        _item("yes", 1, forced, kind="forced", calls=4),
        _item("no", 0, [direct, continued], calls=3),
    ]
    main = answer_rows.training_rows(items)
    shuffled = answer_rows.training_rows(items, shuffle_outcomes_seed=1)
    assert [row["prompt"] for row in main] == [
        [*items[0]["messages"], {"role": "user", "content": prompts.FINAL_NUDGE}],
        items[1]["messages"],
    ]
    assert main[0]["completions"] == [[episode["messages"][-1]] for episode in forced]
    assert main[1]["completions"] == [[direct["messages"][0]], [continued["messages"][0]]]
    for rows, labels in [(main, (1, 0)), (shuffled, (0, 1))]:
        assert rows[0]["rewards"] == [
            rewards.search_reward(p, labels[0], forced=True, total_calls=4) for p in (0.8, 0.2)
        ]
        assert rows[1]["rewards"] == [
            rewards.search_reward(0.8, labels[1], forced=False, total_calls=3),
            rewards.search_reward(0.2, labels[1], forced=True, total_calls=5),
        ]
    assert [{**row, "rewards": permuted["rewards"]} for row, permuted in zip(main, shuffled, strict=True)] == shuffled


def test_leaked_dates_checks_both_formats_in_the_prefix_and_continuations():
    search = {"role": "tool", "content": f"{_DATED_HIT}\n[N2] {_DUE} | Outcome — It passed."}
    fetch = {"role": "tool", "content": "[N3] Outcome\nPublished: 2026-02-02\n\nIt passed."}
    clean = {**_row("clean", 0), "messages": [{"role": "tool", "content": _DATED_HIT}]}
    search_leak = {**clean, "id": "search-leak", "messages": [search]}
    fetch_leak = {**clean, "id": "fetch-leak", "episodes": [{"messages": [fetch]}]}
    quoted = {**clean, "id": "quoted", "messages": [{**fetch, "role": "assistant"}]}
    assert answer_rows.leaked_dates([clean, search_leak, fetch_leak, quoted]) == ["search-leak", "fetch-leak"]


def _audit(items, *, train=None, max_prompt_tokens=0):
    dev = [{**_row("dev", 0), "resolution_date": "2026-03-01"}]
    fresh = [{"id": "fresh", "question": "Will the polar bear find a partner?", "resolution_date": "2026-04-01"}]
    rows = answer_rows.training_rows(items, max_prompt_tokens=max_prompt_tokens)
    return answer_rows.audit(items, rows, items if train is None else train, dev, fresh, 0.5, max_prompt_tokens)


def test_audit_reports_low_answer_rate_short_reasoning_and_future_pages():
    good = _episode("<answer>0.8</answer>")
    clean = [_item("yes", 1, [good]), _item("no", 0, [good])]
    assert _audit(clean)["failures"] == []
    short = _episode("<answer>0.8</answer>", answer_reasoning_tokens=100)
    malformed = _episode("I cannot forecast.", answer_reasoning_tokens=100)
    late = f"[N2] {_DUE} | Result — The bill passed."
    searched = _episode("<answer>0.3</answer>", search_turns=((late,),), answer_reasoning_tokens=900)
    report = _audit([_item("yes", 1, [short]), _item("no", 0, [malformed, searched])])
    assert report["answer_rate"] == pytest.approx(1 / 3)
    assert report["reasoning_tokens_mean"] == 100
    assert report["leaked_histories"] == ["no"]
    assert report["failures"] == [
        "answer_rate=0.3333 below 0.85",
        "reasoning_tokens_mean=100 below 250",
        "1 histories show a page dated on or after the due date",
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
