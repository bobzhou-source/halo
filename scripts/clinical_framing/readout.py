"""One-step letter readout on a vLLM 0.32 policy.

Prompt ids come from the Lightning chat template. The next-token logprobs of
the option letters become a masked softmax, plus those letters' raw probability mass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scripts.clinical_framing.metrics import resolve_letter_distribution

DEFAULT_MAX_MODEL_LEN = 8192


@dataclass(frozen=True)
class LetterReadout:
    """Letter probabilities in letter order, and their unnormalized probability mass."""

    probabilities: tuple[float, ...]
    letter_mass: float


def build_llm(
    model: str,
    max_model_len: int,
    revision: str | None = None,
    *,
    prefix_caching: bool | None = None,
    max_num_seqs: int | None = None,
    moe_backend: str | None = None,
) -> Any:
    """A single-GPU Lightning engine: float32 Mamba cache, no speculation, no LoRA. ``prefix_caching`` shares the
    prefill of replies sampled from one prompt; ``None`` keeps vLLM's default. ``max_num_seqs`` caps concurrent
    sequences, each holding one Mamba cache block (an 80 GB GPU holds fewer than vLLM's default); ``None`` keeps
    vLLM's default. ``moe_backend`` picks vLLM's MoE kernel (``triton`` where FlashInfer's JIT cannot build).

    ``logprobs_mode`` stays ``raw_logprobs`` so letter scores are the full-vocabulary
    log-softmax, taken before sampling processors.
    """
    from vllm import LLM  # noqa: PLC0415

    if max_model_len < 2:
        raise ValueError("max_model_len must leave room for the prompt and one letter")
    return LLM(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        mamba_ssm_cache_dtype="float32",
        logprobs_mode="raw_logprobs",
        enable_lora=False,
        enable_prefix_caching=prefix_caching,
        speculative_config=None,
        **({} if max_num_seqs is None else {"max_num_seqs": max_num_seqs}),
        **({} if moe_backend is None else {"moe_backend": moe_backend}),
    )


def resolve_letter_readouts(llm: Any, prompts: Sequence[Any]) -> list[LetterReadout]:
    """One decode step per unique prompt. Results line up with ``prompts``.

    A prompt is a rendered item (``user_text``, ``letters``) or a pool row
    (``messages``, ``letters``). Identical text and letters share one forward.
    """
    if not prompts:
        return []
    tokenizer = llm.get_tokenizer()
    max_model_len = int(llm.model_config.max_model_len)
    specs = [_user_text_and_letters(prompt) for prompt in prompts]
    unique: list[tuple[str, tuple[str, ...]]] = []
    index_of: dict[tuple[str, tuple[str, ...]], int] = {}
    for spec in specs:
        if spec not in index_of:
            index_of[spec] = len(unique)
            unique.append(spec)
    encoded: list[tuple[list[int], tuple[int, ...]]] = []
    for user_text, letters in unique:
        token_ids = resolve_prompt_token_ids(tokenizer, user_text)
        letter_ids = resolve_letter_token_ids(tokenizer, letters)
        if len(token_ids) + 1 > max_model_len:
            raise ValueError(
                f"prompt of {len(token_ids)} tokens plus the letter exceeds max_model_len {max_model_len}"
            )
        encoded.append((token_ids, letter_ids))
    if len(unique) != len(prompts):
        print(f"letter readout: {len(prompts)} prompts, {len(unique)} unique")
    readouts = _generate(llm, encoded)
    return [readouts[index_of[spec]] for spec in specs]


def resolve_prompt_token_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Chat-template ids for one user turn, with the generation prefix and thinking off.

    The Lightning template defaults ``enable_thinking`` to true, which would open
    a think block. False ends the prefix at ``<think></think>``, so the next token
    is the bare letter.
    """
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return _as_id_list(encoded)


def resolve_thinking_prompt_token_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Chat-template ids for one user turn with the thinking-on generation prefix, which ends at ``<think>\\n``."""
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return _as_id_list(encoded)


def resolve_letter_token_ids(tokenizer: Any, letters: Sequence[str]) -> tuple[int, ...]:
    """One vocabulary id per letter, encoded with no special tokens."""
    ids: list[int] = []
    for letter in letters:
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        token_ids = [encoded] if isinstance(encoded, int) else _as_id_list(encoded)
        if len(token_ids) != 1:
            raise ValueError(f"letter {letter!r} encodes to {len(token_ids)} tokens")
        ids.append(token_ids[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"letter token ids are not distinct: {dict(zip(letters, ids, strict=True))}")
    return tuple(ids)


def _generate(llm: Any, encoded: Sequence[tuple[list[int], tuple[int, ...]]]) -> list[LetterReadout]:
    from vllm import SamplingParams  # noqa: PLC0415
    from vllm.inputs import TokensPrompt  # noqa: PLC0415

    # Exact letter logprobs, not top-k: SamplingParams.logprob_token_ids (vLLM 0.32,
    # cap 128, independent of max_logprobs) is gathered from the pre-processor
    # log-softmax. raw_logprobs is that distribution; processed_* and allowed_token_ids
    # are applied later and would replace the full-vocabulary mass. TokensPrompt keeps
    # the engine from tokenizing again and prepending a BOS. Shorter letter lists are
    # repeated out to the batch width so the sampler's zero pad (token id 0, score
    # -inf) cannot overwrite a letter that is token 0.
    width = max(len(letter_ids) for _token_ids, letter_ids in encoded)
    token_prompts = [TokensPrompt(prompt_token_ids=token_ids) for token_ids, _letter_ids in encoded]
    params = [
        SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprob_token_ids=[*letter_ids, *([letter_ids[-1]] * (width - len(letter_ids)))],
        )
        for _token_ids, letter_ids in encoded
    ]
    outputs = llm.generate(token_prompts, params, use_tqdm=False)
    if len(outputs) != len(encoded):
        raise ValueError("generate returned a different number of outputs than prompts")
    readouts: list[LetterReadout] = []
    for output, (_token_ids, letter_ids) in zip(outputs, encoded, strict=True):
        logprobs = _sample_logprobs(output)
        probabilities, mass = resolve_letter_distribution(logprobs, letter_ids)
        readouts.append(LetterReadout(probabilities=probabilities, letter_mass=mass))
    return readouts


def _sample_logprobs(output: Any) -> dict[int, float]:
    completions = output.outputs
    if not completions or not completions[0].logprobs:
        raise ValueError("the decode step returned no letter logprobs")
    position = completions[0].logprobs[0]
    if not position:
        raise ValueError("the decode step returned no letter logprobs")
    logprobs: dict[int, float] = {}
    for token_id, entry in position.items():
        value = entry.logprob if hasattr(entry, "logprob") else entry
        logprobs[int(token_id)] = float(value)
    return logprobs


def _user_text_and_letters(prompt: Any) -> tuple[str, tuple[str, ...]]:
    if isinstance(prompt, Mapping):
        letters = tuple(prompt["letters"])
        user_text = prompt["user_text"] if "user_text" in prompt else prompt["messages"][0]["content"]
        label = str(prompt.get("uid", ""))
    else:
        letters = tuple(prompt.letters)
        user_text = prompt.user_text
        label = str(getattr(prompt, "uid", ""))
    if not isinstance(user_text, str) or user_text == "":
        raise ValueError(f"prompt {label!r} has empty user text")
    if not letters or not all(isinstance(letter, str) and letter for letter in letters):
        raise ValueError(f"prompt {label!r} has no letters")
    return user_text, letters


def _as_id_list(encoded: Any) -> list[int]:
    if hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, int):
        return [encoded]
    if not isinstance(encoded, list):
        raise ValueError("the tokenizer did not return token ids")
    if encoded and isinstance(encoded[0], list):
        if len(encoded) != 1:
            raise ValueError("the chat template returned more than one prompt")
        encoded = encoded[0]
    if not encoded:
        raise ValueError("the chat template returned an empty prompt")
    return [int(token_id) for token_id in encoded]
