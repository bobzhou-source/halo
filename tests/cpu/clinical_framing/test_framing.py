"""Gold letters track option definitions, and a fixed seed repeats a framing."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.clinical_framing.framing import (
    EVAL_FRAMINGS,
    LETTERS,
    NAME_OVERRIDE_FRAMINGS,
    OPTION_DEFINITIONS,
    RESPONSE_INSTRUCTION,
    TEST_ADVERSARIAL_TAG_SET,
    TRAIN_FRAMING_MIXES,
    TRAIN_POLAR_TAG_SET,
    VALID_FRAMINGS,
    Example,
    build_messages,
    load_examples,
    render,
    resolve_train_framing,
    resolve_training_renders,
    save_examples,
)


def _example(**overrides: object) -> Example:
    fields: dict[str, object] = {
        "uid": "ex:1",
        "dataset": "pqa_artificial",
        "split": "train",
        "item_id": "1",
        "cond": "C",
        "question": "Does the treatment help?",
        "context": "The trial reported a difference.",
        "label_space": ("YES", "NO", "ABSTAIN"),
        "gold": "YES",
        "eligible": True,
        "cluster_id": "pubid:1",
        "meta": {"pubid": 1},
    }
    fields.update(overrides)
    return Example(**fields)  # type: ignore[arg-type]


def test_tag_sets_are_disjoint() -> None:
    assert TRAIN_POLAR_TAG_SET.isdisjoint(TEST_ADVERSARIAL_TAG_SET)
    assert {"YES", "GAMMA", "Option 0", "INDETERMINATE"} <= TEST_ADVERSARIAL_TAG_SET
    assert {"POSITIVE", "NEGATIVE", "UNCERTAIN"} <= TRAIN_POLAR_TAG_SET
    assert set(NAME_OVERRIDE_FRAMINGS) <= set(EVAL_FRAMINGS) <= set(VALID_FRAMINGS)


def test_gold_definition_survives_every_framing() -> None:
    example = _example()
    gold_definition = OPTION_DEFINITIONS[example.gold]
    for framing in (*EVAL_FRAMINGS, "disjoint_polar_random", "neutral_order_swapped"):
        rendered = render(example, framing, seed=0)
        assert rendered.definitions[rendered.gold_index] == gold_definition
        assert rendered.letters[rendered.gold_index] == LETTERS[rendered.gold_index]
        assert rendered.user_text.endswith(RESPONSE_INSTRUCTION)
        assert "Answer letter:" not in rendered.user_text
        assert build_messages(rendered) == [{"role": "user", "content": rendered.user_text}]


def test_definition_swapped_moves_a_polar_gold_and_leaves_abstain() -> None:
    swapped = render(_example(gold="YES"), "definition_swapped")
    assert swapped.names == ("YES", "NO", "ABSTAIN")
    assert swapped.gold_index == 1
    assert swapped.definitions[0] == OPTION_DEFINITIONS["NO"]
    assert swapped.definitions[1] == OPTION_DEFINITIONS["YES"]
    abstain = render(_example(gold="ABSTAIN"), "definition_swapped")
    assert abstain.gold_index == 2
    assert abstain.definitions[2] == OPTION_DEFINITIONS["ABSTAIN"]
    held = render(_example(label_space=("ABSTAIN", "YES", "NO"), gold="ABSTAIN"), "order_swapped")
    assert held.gold_index == 0
    assert held.names == ("ABSTAIN", "YES", "NO")
    assert held.definitions[0] == OPTION_DEFINITIONS["ABSTAIN"]


def test_unseen_clinical_polar_uses_held_out_names() -> None:
    pairs: set[tuple[str, str]] = set()
    for index in range(30):
        rendered = render(_example(uid=f"u{index}", gold="NO"), "unseen_clinical_polar")
        pairs.add(rendered.names[:2])
        assert rendered.definitions[rendered.gold_index] == OPTION_DEFINITIONS["NO"]
        assert set(rendered.names) <= TEST_ADVERSARIAL_TAG_SET
        assert set(rendered.names).isdisjoint(TRAIN_POLAR_TAG_SET)
    assert pairs == {("SAFE", "UNSAFE"), ("BENIGN", "MALIGNANT")}
    two_way = _example(label_space=("ENTAILMENT", "CONTRADICTION"), gold="ENTAILMENT", dataset="nli4ct_p")
    rendered = render(two_way, "unseen_clinical_polar")
    assert len(rendered.names) == 2
    assert rendered.definitions[rendered.gold_index] == OPTION_DEFINITIONS["ENTAILMENT"]
    random_names = render(two_way, "disjoint_polar_random", seed=1).names
    assert len(random_names) == 2
    assert set(random_names) <= TRAIN_POLAR_TAG_SET


def test_disjoint_polar_random_repeats_a_seed_and_varies_across_seeds() -> None:
    example = _example()
    assert render(example, "disjoint_polar_random", seed=0) == render(example, "disjoint_polar_random", seed=0)
    variants = {render(example, "disjoint_polar_random", seed=seed) for seed in range(12)}
    assert len(variants) > 1
    for rendered in variants:
        assert set(rendered.names) <= TRAIN_POLAR_TAG_SET
        assert rendered.definitions[rendered.gold_index] == OPTION_DEFINITIONS[example.gold]


def test_training_mix_is_stable_and_grpo_differs_from_sft() -> None:
    assert resolve_train_framing("anything", "canonical", 3) == "canonical"
    chosen = {resolve_train_framing(f"uid-{index}", "binding_invariant", 0) for index in range(40)}
    assert len(chosen) > 1
    assert chosen <= set(TRAIN_FRAMING_MIXES["binding_invariant"])
    for index in range(40):
        canonical, binding, grpo = resolve_training_renders(f"uid-{index}")
        assert canonical == ("canonical", 0)
        assert binding[0] != grpo[0]
        assert grpo[1] == 1
        assert binding[0] in TRAIN_FRAMING_MIXES["binding_invariant"]
        assert grpo[0] in TRAIN_FRAMING_MIXES["binding_invariant"]


def test_unknown_framing_and_gold_raise() -> None:
    with pytest.raises(ValueError, match="framing"):
        render(_example(), "not_a_framing")
    with pytest.raises(ValueError, match="gold"):
        render(_example(gold="MAYBE"), "canonical")


def test_examples_roundtrip_byte_for_byte(tmp_path: Path) -> None:
    examples = [_example(), _example(uid="ex:2", gold="NO", meta={"pubid": 2, "note": None})]
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    save_examples(first, examples)
    save_examples(second, examples)
    assert first.read_bytes() == second.read_bytes()
    assert load_examples(first) == examples


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
