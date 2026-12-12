"""CPU tests for archive-tool forecast episodes and their offline-GRPO rows."""

import json

import pytest

from forecasting import agent, generate, prompts, rewards, search_env

_DOCS = [
    {"doc_id": "D1", "title": "Senate vote scheduled", "published_date": "2025-01-02", "text": "The vote is set."},
    {"doc_id": "D2", "title": "Weather report", "published_date": "2025-01-03", "text": "Rain expected."},
]
_SAMPLING = agent.Sampling(temperature=0.7, top_p=1.0, max_tokens=64, reasoning_effort="medium", timeout=5)


def _reply(content="", reasoning="think", calls=(), tokens=10):
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": "tool_calls" if calls else "stop",
        "prompt_tokens": 100,
        "completion_tokens": tokens,
        "reasoning_tokens": None,
        "tool_calls": [
            {"id": f"c{index}", "name": name, "arguments": json.dumps(arguments)}
            for index, (name, arguments) in enumerate(calls)
        ],
    }


class _Server:
    """Replays scripted replies and records each request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, base_url, **request):
        self.requests.append(request)
        return self.replies.pop(0)


def _episode(monkeypatch, replies, **kwargs):
    server = _Server(replies)
    monkeypatch.setattr(generate, "chat_completion", server)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    episode = agent.run_episode(
        "http://x",
        model="m",
        messages=messages,
        archive=search_env.SearchArchive(_DOCS),
        seed=7,
        sampling=kwargs.pop("sampling", _SAMPLING),
        **kwargs,
    )
    return episode, server


def test_episode_runs_the_tool_and_feeds_its_output_back(monkeypatch):
    episode, server = _episode(
        monkeypatch,
        [_reply(calls=[("web_search", {"query": "senate vote"})]), _reply("p <answer>0.7</answer>", tokens=5)],
    )
    assert episode["content"] == "p <answer>0.7</answer>"
    assert episode["tool_calls"] == 1 and not episode["forced"]
    assert episode["completion_tokens"] == 15
    call, tool, final = episode["messages"]
    assert call["role"] == "assistant" and call["reasoning_content"] == "think"
    assert call["tool_calls"][0]["function"] == {"name": "web_search", "arguments": '{"query": "senate vote"}'}
    assert tool == {
        "role": "tool",
        "tool_call_id": "c0",
        "name": "web_search",
        "content": "[D1] 2025-01-02 | Senate vote scheduled — The vote is set.\n\n"
        + prompts.budget_line(search_env.MAX_TOOL_TURNS - 1, agent.MAX_CALLS - 1),
    }
    assert final == {"role": "assistant", "content": "p <answer>0.7</answer>", "reasoning_content": "think"}
    first, second = server.requests
    assert first["tools"] == search_env.TOOLS and first["tool_choice"] == "auto"
    assert first["seed"] == 7 and second["seed"] == generate.sample_seed("7", 1)
    assert second["messages"][2:] == [call, tool]


def test_spent_turn_budget_forces_an_answer_and_ignores_late_calls(monkeypatch):
    search = [("web_search", {"query": "vote"})]
    replies = [_reply(calls=search) for _ in range(search_env.MAX_TOOL_TURNS)]
    replies.append(_reply("<answer>0.4</answer>", calls=search))
    episode, server = _episode(monkeypatch, replies)
    assert episode["forced"] and episode["tool_calls"] == search_env.MAX_TOOL_TURNS
    assert len(episode["turns"]) == search_env.MAX_TOOL_TURNS + 1
    last = server.requests[-1]
    assert last["tool_choice"] == "none"
    assert last["messages"][-1] == {"role": "user", "content": prompts.FINAL_NUDGE}
    assert episode["messages"][-1]["role"] == "assistant" and "tool_calls" not in episode["messages"][-1]
    assert episode["turns"][-1]["calls"] == []


def test_a_forced_turn_without_an_answer_is_sampled_again_then_kept(monkeypatch):
    search = [("web_search", {"query": "vote"})]
    replies = [_reply(calls=search) for _ in range(search_env.MAX_TOOL_TURNS)]
    replies += [_reply("calls a tool as text"), _reply("p <answer>0.3</answer>")]
    episode, server = _episode(monkeypatch, replies)
    assert episode["content"] == "p <answer>0.3</answer>" and episode["forced_retries"] == 1
    nudges = [message for message in episode["messages"] if message["role"] == "user"]
    assert nudges == [{"role": "user", "content": prompts.FINAL_NUDGE}]
    assert server.requests[-1]["messages"][-1] == nudges[0]
    assert server.requests[-1]["seed"] != server.requests[-2]["seed"]
    replies = [_reply(calls=search) for _ in range(search_env.MAX_TOOL_TURNS)]
    replies += [_reply("no answer")] * (agent.FORCED_RETRIES + 1)
    episode, _server = _episode(monkeypatch, replies)
    assert episode["content"] == "no answer" and episode["forced_retries"] == agent.FORCED_RETRIES
    assert len(episode["turns"]) == search_env.MAX_TOOL_TURNS + agent.FORCED_RETRIES + 1


def test_call_budget_answers_extra_calls_with_an_error_then_forces(monkeypatch):
    calls = [("fetch_page", {"doc_id": "D1"})] * 3
    episode, server = _episode(monkeypatch, [_reply(calls=calls), _reply("<answer>0.5</answer>")], calls=2)
    outputs = [message["content"] for message in episode["messages"] if message["role"] == "tool"]
    assert outputs[0].startswith("[D1]") and outputs[1].startswith("[D1]")
    assert outputs[2].startswith("Error: the tool call budget is spent")
    assert "budget" not in outputs[0] and outputs[2].endswith(prompts.budget_line(0, 0))
    assert "spent" in prompts.budget_line(0, 3) and "3 calls over 2 rounds" in prompts.budget_line(2, 3)
    assert episode["tool_calls"] == 3 and episode["forced"]
    assert server.requests[-1]["tool_choice"] == "none"


def test_hosted_requests_carry_no_reasoning_history(monkeypatch):
    hosted = agent.Sampling(**{**_SAMPLING.__dict__, "api_key": "k"})
    _episode_result, server = _episode(
        monkeypatch,
        [_reply(calls=[("web_search", {"query": "vote"})]), _reply("<answer>0.5</answer>")],
        sampling=hosted,
    )
    assert all("reasoning_content" not in message for message in server.requests[1]["messages"])


def test_branch_point_cuts_mid_episode_and_leaves_tools_to_compete_over(monkeypatch):
    two = [("web_search", {"query": "vote"}), ("web_search", {"query": "poll"})]
    replies = [_reply(calls=two) for _ in range(search_env.MAX_TOOL_TURNS)] + [_reply("<answer>0.4</answer>")]
    forced, _ = _episode(monkeypatch, replies)
    prefix, tool_turns, calls = agent.branch_point(forced)
    tool_turn_ends = [i for i, m in enumerate(forced["messages"]) if m["role"] == "assistant" and m.get("tool_calls")]
    assert prefix == forced["messages"][: tool_turn_ends[agent.BRANCH_TURNS]] and prefix[-1]["role"] == "tool"
    assert (tool_turns, calls) == (search_env.MAX_TOOL_TURNS - agent.BRANCH_TURNS, agent.MAX_CALLS - 4)
    many = [("web_search", {"query": str(i)}) for i in range(agent.MAX_CALLS - 1)]
    greedy, _ = _episode(monkeypatch, [_reply(calls=many), _reply(calls=two), _reply("<answer>0.4</answer>")])
    assert agent.branch_point(greedy) is None
    direct, _ = _episode(monkeypatch, [_reply("<answer>0.4</answer>")])
    assert agent.branch_point(direct) is None


def _scripted(content, calls, tokens, nudge=False, prompt_tokens=100):
    head = [{"role": "user", "content": prompts.FINAL_NUDGE}] if nudge else []
    first = {"role": "assistant", "content": content, "reasoning_content": "r"}
    return {
        "content": content,
        "tool_calls": calls,
        "completion_tokens": tokens,
        "forced": nudge,
        "messages": [*head, first],
        "turns": [{"prompt_tokens": prompt_tokens}],
    }


def _trajectory(item_id, label, decision, branch=None):
    prompt = [{"role": "system", "content": "s"}, {"role": "user", "content": item_id}]
    return {
        "id": item_id,
        "label": label,
        "prompt": prompt,
        "reasoning_effort": "medium",
        "decision": decision,
        "branch": branch,
    }


def test_rows_reward_the_whole_trajectory_with_the_search_reward():
    decision = [
        _scripted("<answer>0.8</answer>", 0, 100),
        _scripted("<answer>0.8</answer>", 5, 100),
        _scripted("<answer>0.2</answer>", 0, 50),
        _scripted("no answer", 0, 10),
    ]
    prefix = [{"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": []}]
    branch = {
        "prefix": prefix,
        "calls": 2,
        "episodes": [_scripted("<answer>0.9</answer>", 2, 9), _scripted("<answer>0.9</answer>", 0, 9, nudge=True)],
    }
    (decision_row, branch_row) = agent.training_rows([_trajectory("q", 1, decision, branch)])
    assert decision_row["prompt"] == _trajectory("q", 1, decision)["prompt"]
    assert decision_row["completions"] == [[episode["messages"][0]] for episode in decision]
    assert json.loads(decision_row["tools"]) == search_env.TOOLS
    assert decision_row["rewards"] == [
        rewards.search_reward(0.8, 1, forced=False, total_calls=0),
        rewards.search_reward(0.8, 1, forced=False, total_calls=5),
        rewards.search_reward(0.2, 1, forced=False, total_calls=0),
        rewards.MALFORMED_REWARD,
    ]
    assert branch_row["rewards"] == [
        rewards.search_reward(0.9, 1, forced=False, total_calls=4),
        rewards.search_reward(0.9, 1, forced=True, total_calls=2),
    ]
    assert branch_row["rewards"][0] - branch_row["rewards"][1] == pytest.approx(rewards.FORCED_COST)


def test_rows_leave_out_only_the_group_whose_prompt_passes_the_cap():
    decision = [_scripted(f"<answer>{p}</answer>", 0, 9, prompt_tokens=900) for p in (0.8, 0.2)]
    episodes = [_scripted(f"<answer>{p}</answer>", 0, 9, prompt_tokens=1200) for p in (0.9, 0.1)]
    trajectory = _trajectory("q", 1, decision, {"prefix": [], "calls": 2, "episodes": episodes})
    assert len(agent.training_rows([trajectory])) == 2
    (row,) = agent.training_rows([trajectory], max_prompt_tokens=1000)
    assert row["completions"] == [[episode["messages"][0]] for episode in decision]


def test_permuted_rows_score_against_labels_shuffled_across_questions():
    trajectories = [
        _trajectory(
            f"q{index}", index % 2, [_scripted("<answer>0.9</answer>", 0, 9), _scripted("<answer>0.1</answer>", 0, 9)]
        )
        for index in range(6)
    ]
    shuffled = rewards.permute_labels([item["label"] for item in trajectories], 3)
    rows = agent.training_rows(trajectories, shuffle_outcomes_seed=3)
    for row, label in zip(rows, shuffled, strict=True):
        assert (row["rewards"][0] > row["rewards"][1]) == (label == 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
