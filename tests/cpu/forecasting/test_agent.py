"""CPU tests for archive-tool forecast episodes: tool turns until a voluntary answer, and the forced answer once the
turn, call or context ceiling is reached."""

import json

import pytest

from forecasting import agent, generate, prompts, search_env

_DOCS = [
    {"doc_id": "D1", "title": "Senate vote scheduled", "published_date": "2025-01-02", "text": "The vote is set."},
    {"doc_id": "D2", "title": "Weather report", "published_date": "2025-01-03", "text": "Rain expected."},
]
_SAMPLING = agent.Sampling(temperature=0.7, top_p=1.0, max_tokens=64, reasoning_effort="medium", timeout=5)


def _reply(content="", reasoning="think", calls=(), tokens=10, prompt_tokens=100):
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": "tool_calls" if calls else "stop",
        "prompt_tokens": prompt_tokens,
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
    assert episode["tool_calls"] == 1 and not episode["forced"] and episode["stop"] == "voluntary"
    assert episode["completion_tokens"] == 15 and episode["context_tokens"] == 105
    call, tool, final = episode["messages"]
    assert call["role"] == "assistant" and call["reasoning_content"] == "think"
    assert call["tool_calls"][0]["function"] == {"name": "web_search", "arguments": '{"query": "senate vote"}'}
    assert tool == {
        "role": "tool",
        "tool_call_id": "c0",
        "name": "web_search",
        "content": "[D1] 2025-01-02 | Senate vote scheduled — The vote is set.",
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
    assert episode["stop"] == "turns" and episode["forced"] and episode["tool_calls"] == search_env.MAX_TOOL_TURNS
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
    assert outputs[2] == "Error: no more tool calls are available; answer with what you have."
    assert episode["tool_calls"] == 3 and episode["stop"] == "calls"
    assert server.requests[-1]["tool_choice"] == "none"


def test_a_long_context_forces_an_answer_with_an_output_budget_that_fits(monkeypatch):
    wide = agent.Sampling(**{**_SAMPLING.__dict__, "max_tokens": 4096})
    search = [("web_search", {"query": "senate vote"})]
    replies = [_reply(calls=search, prompt_tokens=26000, tokens=2500), _reply("<answer>0.6</answer>")]
    episode, server = _episode(monkeypatch, replies, sampling=wide)
    (tool,) = [message for message in episode["messages"] if message["role"] == "tool"]
    next_prompt = 28500 + len(tool["content"]) // agent.CHARS_PER_TOKEN
    assert episode["stop"] == "context" and episode["forced"] and episode["content"] == "<answer>0.6</answer>"
    assert server.requests[-1]["tool_choice"] == "none"
    assert server.requests[-1]["max_tokens"] == agent.EPISODE_MODEL_LEN - next_prompt - agent.CONTEXT_MARGIN
    # Below the context stop the model keeps its tools and its full output budget.
    episode, server = _episode(monkeypatch, [_reply(calls=search, prompt_tokens=20000), *replies[1:]], sampling=wide)
    assert episode["stop"] == "voluntary" and server.requests[-1]["max_tokens"] == 4096


def test_tool_replies_that_would_overflow_are_withheld_and_the_answer_is_forced(monkeypatch):
    fetch = [("fetch_page", {"doc_id": "D1"})]
    replies = [_reply(calls=fetch, prompt_tokens=31000, tokens=500), _reply("<answer>0.5</answer>")]
    wide = agent.Sampling(**{**_SAMPLING.__dict__, "max_tokens": 4096})
    episode, server = _episode(monkeypatch, replies, sampling=wide)
    (tool,) = [message for message in episode["messages"] if message["role"] == "tool"]
    assert tool["content"].startswith("Error: this reply would overflow the context window")
    assert episode["stop"] == "context"
    assert server.requests[-1]["max_tokens"] == agent.EPISODE_MODEL_LEN - 31500 - agent.CONTEXT_MARGIN


def test_hosted_requests_carry_no_reasoning_history(monkeypatch):
    hosted = agent.Sampling(**{**_SAMPLING.__dict__, "api_key": "k"})
    _episode_result, server = _episode(
        monkeypatch,
        [_reply(calls=[("web_search", {"query": "vote"})]), _reply("<answer>0.5</answer>")],
        sampling=hosted,
    )
    assert all("reasoning_content" not in message for message in server.requests[1]["messages"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
