"""CPU tests for archive-tool forecast episodes and their offline-GRPO rows."""

import json

import pytest

from forecasting import agent, generate, prompts, rewards, scoring, search_env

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
        [_reply(calls=[("search_archive", {"query": "senate vote"})]), _reply("p <answer>0.7</answer>", tokens=5)],
    )
    assert episode["content"] == "p <answer>0.7</answer>"
    assert episode["tool_calls"] == 1 and not episode["forced"]
    assert episode["completion_tokens"] == 15
    call, tool, final = episode["messages"]
    assert call["role"] == "assistant" and call["reasoning_content"] == "think"
    assert call["tool_calls"][0]["function"] == {"name": "search_archive", "arguments": '{"query": "senate vote"}'}
    assert tool == {
        "role": "tool",
        "tool_call_id": "c0",
        "name": "search_archive",
        "content": search_env.run_tool(search_env.SearchArchive(_DOCS), "search_archive", {"query": "senate vote"}),
    }
    assert "[D1]" in tool["content"]
    assert final == {"role": "assistant", "content": "p <answer>0.7</answer>", "reasoning_content": "think"}
    first, second = server.requests
    assert first["tools"] == search_env.TOOLS and first["tool_choice"] == "auto"
    assert first["seed"] == 7 and second["seed"] == generate.sample_seed("7", 1)
    assert second["messages"][2:] == [call, tool]


def test_spent_turn_budget_forces_an_answer_and_ignores_late_calls(monkeypatch):
    search = [("search_archive", {"query": "vote"})]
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
    search = [("search_archive", {"query": "vote"})]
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
    calls = [("open_article", {"doc_id": "D1"})] * 3
    episode, server = _episode(monkeypatch, [_reply(calls=calls), _reply("<answer>0.5</answer>")], calls=2)
    outputs = [message["content"] for message in episode["messages"] if message["role"] == "tool"]
    assert outputs[0].startswith("[D1]") and outputs[1].startswith("[D1]")
    assert outputs[2].startswith("Error: the tool call budget is spent")
    assert episode["tool_calls"] == 3 and episode["forced"]
    assert server.requests[-1]["tool_choice"] == "none"


def test_hosted_requests_carry_no_reasoning_history(monkeypatch):
    hosted = agent.Sampling(**{**_SAMPLING.__dict__, "api_key": "k"})
    _episode_result, server = _episode(
        monkeypatch,
        [_reply(calls=[("search_archive", {"query": "vote"})]), _reply("<answer>0.5</answer>")],
        sampling=hosted,
    )
    assert all("reasoning_content" not in message for message in server.requests[1]["messages"])


def test_branch_point_drops_the_answer_and_the_nudge(monkeypatch):
    search = [("search_archive", {"query": "vote"})]
    replies = [_reply(calls=search) for _ in range(search_env.MAX_TOOL_TURNS)] + [_reply("<answer>0.4</answer>")]
    forced, _ = _episode(monkeypatch, replies)
    prefix, tool_turns, calls = agent.branch_point(forced)
    assert prefix == forced["messages"][:-2] and prefix[-1]["role"] == "tool"
    assert (tool_turns, calls) == (0, agent.MAX_CALLS - search_env.MAX_TOOL_TURNS)
    direct, _ = _episode(monkeypatch, [_reply("<answer>0.4</answer>")])
    assert agent.branch_point(direct) is None


def _scripted(content, calls, tokens, nudge=False):
    head = [{"role": "user", "content": prompts.FINAL_NUDGE}] if nudge else []
    first = {"role": "assistant", "content": content, "reasoning_content": "r"}
    return {
        "content": content,
        "tool_calls": calls,
        "completion_tokens": tokens,
        "forced": nudge,
        "messages": [*head, first],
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


def test_rows_score_the_episode_outcome_and_break_ties_by_efficiency():
    decision = [
        _scripted("<answer>0.8</answer>", 0, 100),
        _scripted("<answer>0.8</answer>", 3, 100),
        _scripted("<answer>0.2</answer>", 0, 50),
        _scripted("no answer", 0, 10),
    ]
    prefix = [{"role": "assistant", "content": "", "reasoning_content": "r", "tool_calls": []}]
    branch = {
        "prefix": prefix,
        "calls": 2,
        "episodes": [
            _scripted("<answer>0.9</answer>", 0, 9, nudge=True),
            _scripted("<answer>0.1</answer>", 0, 9, True),
        ],
    }
    (decision_row, branch_row) = agent.training_rows([_trajectory("q", 1, decision, branch)])
    assert decision_row["prompt"] == _trajectory("q", 1, decision)["prompt"]
    assert decision_row["completions"] == [[episode["messages"][0]] for episode in decision]
    assert json.loads(decision_row["tools"]) == search_env.TOOLS
    shaped = decision_row["rewards"]
    assert shaped[0] > shaped[1] > shaped[2] > shaped[3]
    primary = [scoring.paper_log_reward(p, 1) for p in (0.8, 0.8, 0.2, None)]
    gap = min(abs(a - b) for a in primary for b in primary if a != b)
    assert all(abs(r - p) <= gap / 4 for r, p in zip(shaped, primary, strict=True))
    nudge = {"role": "user", "content": prompts.FINAL_NUDGE}
    assert branch_row["prompt"] == [*_trajectory("q", 1, decision)["prompt"], *prefix, nudge]
    assert branch_row["completions"] == [[episode["messages"][1]] for episode in branch["episodes"]]
    assert branch_row["rewards"][0] > branch_row["rewards"][1]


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


def test_efficiency_prefers_few_calls_then_brevity():
    assert agent.efficiency(0, 0) == agent.efficiency(agent.EFFICIENT_CALLS, 0) == 1.0
    assert agent.efficiency(agent.EFFICIENT_CALLS + 2, 0) < agent.efficiency(agent.EFFICIENT_CALLS + 1, 0)
    assert agent.efficiency(1, 100) > agent.efficiency(1, 2000) > agent.efficiency(1, agent.CONCISE_TOKENS) == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
