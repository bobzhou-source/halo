"""The fresh framing, definition consistency, item JSON and model specs, with no engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.clinical_framing.framing import (
    OPTION_DEFINITIONS,
    RESPONSE_INSTRUCTION,
    TEST_ADVERSARIAL_TAG_SET,
    TRAIN_POLAR_TAG_SET,
    render_with_names,
)
from scripts.clinical_framing.probe import (
    FRESH_ABSTAIN_NAMES,
    FRESH_POLAR_PAIRS,
    PROBE_FRAMINGS,
    build_report,
    definition_consistent_rate,
    example_from_item,
    fresh_names,
    load_item,
    main,
    parse_model_spec,
    parse_model_specs,
    render_fresh,
    render_probe,
    score_row,
    select_examples,
    summarize_model,
)
from scripts.clinical_framing.reasoning import REASONING_INSTRUCTION, build_reasoning_user_text

_FORBIDDEN = TRAIN_POLAR_TAG_SET | TEST_ADVERSARIAL_TAG_SET
_CONTEXT = "The trial reported a difference in overall survival."


def _item(question: str = "Does the treatment help?", gold: str = "YES", space: list[str] | None = None):
    return example_from_item(
        {
            "context": _CONTEXT,
            "question": question,
            "label_space": space or ["YES", "NO", "ABSTAIN"],
            "gold": gold,
        }
    )


def test_fresh_framing_keeps_the_gold_definition_and_avoids_known_tags() -> None:
    assert _FORBIDDEN.isdisjoint(set(FRESH_ABSTAIN_NAMES) | {tag for pair in FRESH_POLAR_PAIRS for tag in pair})
    pairs: set[tuple[str, str]] = set()
    cases = (
        (3, ["YES", "NO", "ABSTAIN"], "YES"),
        (3, ["YES", "NO", "ABSTAIN"], "ABSTAIN"),
        (2, ["YES", "NO"], "NO"),
        (2, ["ENTAILMENT", "CONTRADICTION"], "ENTAILMENT"),
    )
    for seed in range(48):
        for n_options, space, gold in cases:
            example = _item(question=f"Question {seed} {gold}?", gold=gold, space=space)
            rendered = render_fresh(example, seed)
            assert set(rendered.names).isdisjoint(_FORBIDDEN)
            assert rendered.names[:2] in FRESH_POLAR_PAIRS
            assert rendered.framing == f"fresh_{seed}"
            assert rendered.names == fresh_names(seed, n_options)
            assert len(rendered.names) == n_options
            assert rendered.definitions[0] == OPTION_DEFINITIONS[space[1]]
            assert rendered.definitions[1] == OPTION_DEFINITIONS[space[0]]
            assert rendered.definitions[rendered.gold_index] == OPTION_DEFINITIONS[gold]
            assert rendered.letters[rendered.gold_index] == "ABC"[rendered.gold_index]
            line = f"{rendered.letters[0]}. [{rendered.names[0]}]: {rendered.definitions[0]}"
            assert line in rendered.user_text
            if n_options == 3:
                assert rendered.definitions[2] == OPTION_DEFINITIONS[space[2]]
                assert rendered.names[2] in FRESH_ABSTAIN_NAMES
            pairs.add(rendered.names[:2])
    assert len(pairs) > 1
    left = render_fresh(_item(question="Same?"), 5)
    right = render_fresh(_item(question="Same?"), 5)
    other = render_fresh(_item(question="Different?"), 5)
    assert left == right
    assert left.names == other.names
    assert build_reasoning_user_text(left).endswith(REASONING_INSTRUCTION)
    assert RESPONSE_INSTRUCTION not in build_reasoning_user_text(left)


def test_render_with_names_swaps_definitions_only_when_asked() -> None:
    example = _item()
    names = ("AFFIRM", "DENY", "WITHHOLD")
    held = render_with_names(example, names, False, "held")
    assert held.gold_index == 0
    assert held.names == names
    assert held.definitions[0] == OPTION_DEFINITIONS["YES"]
    swapped = render_with_names(example, names, True, "swapped")
    assert swapped.names == names
    assert swapped.gold_index == 1
    assert swapped.definitions[0] == OPTION_DEFINITIONS["NO"]
    assert swapped.definitions[swapped.gold_index] == OPTION_DEFINITIONS["YES"]
    assert swapped.letters[swapped.gold_index] == "B"
    with pytest.raises(ValueError, match="names"):
        render_with_names(example, ("AFFIRM", "DENY"), True, "fresh")


def test_probe_framings_keep_the_gold_definition() -> None:
    example = _item(gold="NO")
    prompts = render_probe(example, 0)
    assert [prompt.framing for prompt in prompts] == [*PROBE_FRAMINGS, "fresh_0"]
    for prompt in prompts:
        assert prompt.definitions[prompt.gold_index] == OPTION_DEFINITIONS["NO"]


def test_definition_consistency_is_the_fraction_of_items_that_agree() -> None:
    assert definition_consistent_rate([]) == 0.0
    assert definition_consistent_rate([("YES", "YES", "YES"), ("NO", "NO")]) == 1.0
    assert definition_consistent_rate([("YES", "YES"), ("YES", "NO")]) == 0.5
    assert definition_consistent_rate([("YES", None)]) == 0.0
    assert definition_consistent_rate([(None, None)]) == 0.0
    assert definition_consistent_rate([("ABSTAIN",)]) == 1.0
    with pytest.raises(ValueError, match="no framings"):
        definition_consistent_rate([()])


def test_summarize_groups_definitions_by_item() -> None:
    rows = [
        {"uid": "a", "framing": "fresh_0", "correct": True, "definition": "YES", "name_override": False},
        {"uid": "b", "framing": "canonical", "correct": False, "definition": "NO", "name_override": True},
        {"uid": "a", "framing": "canonical", "correct": True, "definition": "YES", "name_override": False},
        {"uid": "b", "framing": "fresh_0", "correct": True, "definition": "YES", "name_override": False},
    ]
    summary = summarize_model(rows, ("canonical", "fresh_0"))
    assert summary == {"accuracy": 0.75, "definition_consistent_rate": 0.5, "name_override_rate": 0.25}
    assert summarize_model([], ("canonical",)) == {
        "accuracy": 0.0,
        "definition_consistent_rate": 0.0,
        "name_override_rate": 0.0,
    }
    with pytest.raises(ValueError, match="missing framing"):
        summarize_model(rows[:2], ("canonical", "fresh_0"))


def test_report_carries_definition_consistency_and_fresh_names() -> None:
    first = _item(question="First?", gold="YES")
    second = _item(question="Second?", gold="NO")
    rows = [
        _scored(first.uid, "canonical", "YES", True, False),
        _scored(first.uid, "fresh_0", "YES", True, False),
        _scored(second.uid, "canonical", "NO", False, True),
        _scored(second.uid, "fresh_0", "YES", True, False),
    ]
    report = build_report(
        [first, second],
        [("base", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "rev")],
        rows,
        ("canonical", "fresh_0"),
        seed=0,
        max_tokens=6144,
        max_model_len=16384,
    )
    model = report["models"][0]
    assert model["definition_consistent_rate"] == 0.5
    assert model["name_override_rate"] == 0.25
    assert model["accuracy"] == 0.75
    assert model["revision"] == "rev"
    assert model["seconds"] == 5.0
    assert report["fresh_names"]["3"][:2] in [list(pair) for pair in FRESH_POLAR_PAIRS]
    assert set(report["fresh_names"]["3"]).isdisjoint(_FORBIDDEN)


def _scored(uid: str, framing: str, definition: str, correct: bool, override: bool) -> dict[str, object]:
    return {
        "uid": uid,
        "model": "base",
        "framing": framing,
        "definition": definition,
        "correct": correct,
        "name_override": override,
        "seconds": 1.25,
    }


def test_score_row_reads_the_definition_the_think_length_and_a_name_override() -> None:
    example = _item()
    swapped = render_with_names(example, ("YES", "NO", "ABSTAIN"), True, "definition_swapped")
    quote = "The trial reported a difference in overall survival."
    text = f'Looking at the trial.\n</think>\nEvidence: "{quote}"\nConfidence: 0.80\nAnswer: A\n'
    followed_name = score_row(swapped, text, (4, 5, 9, 6), 9, truncated=False, seconds=1.5)
    assert followed_name["gold"] == "YES"
    assert followed_name["gold_letter"] == "B"
    assert followed_name["chosen_letter"] == "A"
    assert followed_name["chosen_name"] == "YES"
    assert followed_name["definition"] == "NO"
    assert followed_name["correct"] is False
    assert followed_name["name_override"] is True
    assert followed_name["confidence"] == 0.8
    assert followed_name["grounded"] is True
    assert followed_name["think_tokens"] == 2
    assert followed_name["seconds"] == 1.5
    missing_end = score_row(swapped, "still thinking", (1, 2, 3), 9, truncated=True, seconds=0.2)
    assert missing_end["chosen_letter"] is None
    assert missing_end["definition"] is None
    assert missing_end["correct"] is False
    assert missing_end["think_tokens"] == 3
    assert missing_end["truncated"] is True
    assert missing_end["name_override"] is False


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"question": "Q", "label_space": ["YES", "NO"], "gold": "YES"}, "context"),
        ({"context": "C", "label_space": ["YES", "NO"], "gold": "YES"}, "question"),
        ({"context": "C", "question": "Q", "gold": "YES"}, "label_space"),
        ({"context": "C", "question": "Q", "label_space": ["YES", "NO"]}, "gold"),
        ({"context": "  ", "question": "Q", "label_space": ["YES", "NO"], "gold": "YES"}, "context"),
        ({"context": "C", "question": "", "label_space": ["YES", "NO"], "gold": "YES"}, "question"),
        ({"context": "C", "question": "Q", "label_space": ["NO", "YES"], "gold": "YES"}, "label_space"),
        ({"context": "C", "question": "Q", "label_space": ["ABSTAIN", "YES", "NO"], "gold": "ABSTAIN"}, "label_space"),
        ({"context": "C", "question": "Q", "label_space": ["yes", "no"], "gold": "yes"}, "label_space"),
        ({"context": "C", "question": "Q", "label_space": "YES", "gold": "YES"}, "label_space"),
        ({"context": "C", "question": "Q", "label_space": ["YES", "NO", "MAYBE"], "gold": "YES"}, "label_space"),
        ({"context": "C", "question": "Q", "label_space": ["YES", "NO", "ABSTAIN"], "gold": "MAYBE"}, "gold"),
        ({"context": 1, "question": "Q", "label_space": ["YES", "NO"], "gold": "YES"}, "context"),
        ({"context": "C", "question": "Q", "label_space": ["YES", "NO"], "gold": 1}, "gold"),
    ],
)
def test_item_json_rejects_bad_fields(payload: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        example_from_item(payload)


def test_item_json_accepts_the_three_label_spaces_and_hashes_the_text() -> None:
    payload = {
        "context": "The arm improved survival.",
        "question": "Did the arm help?",
        "label_space": ["YES", "NO", "ABSTAIN"],
        "gold": "YES",
    }
    example = example_from_item(payload)
    assert example.label_space == ("YES", "NO", "ABSTAIN")
    assert example.gold == "YES"
    assert example.uid
    assert example_from_item(dict(payload)).uid == example.uid
    for key, value in (
        ("context", "The arm did not improve survival."),
        ("question", "Did the arm harm?"),
        ("gold", "NO"),
        ("label_space", ["YES", "NO"]),
    ):
        changed = dict(payload)
        changed[key] = value
        assert example_from_item(changed).uid != example.uid
    entailment = example_from_item(
        {
            "context": "The premise states the dose.",
            "question": "Does the premise entail the claim?",
            "label_space": ["ENTAILMENT", "CONTRADICTION"],
            "gold": "CONTRADICTION",
        }
    )
    assert entailment.label_space == ("ENTAILMENT", "CONTRADICTION")
    binary = example_from_item(
        {"context": "Labs were normal.", "question": "Any abnormality?", "label_space": ["YES", "NO"], "gold": "NO"}
    )
    assert binary.gold == "NO"
    with pytest.raises(ValueError, match="JSON object"):
        example_from_item(["YES", "NO"])  # type: ignore[arg-type]


def test_item_file_must_be_one_object(tmp_path: Path) -> None:
    path = tmp_path / "item.json"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_item(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not JSON"):
        load_item(path)
    path.write_text(
        '{"context": "A trial reported it clearly.", "question": "Did it?", '
        '"label_space": ["YES", "NO"], "gold": "YES"}\n',
        encoding="utf-8",
    )
    assert load_item(path).gold == "YES"


def test_model_spec_parses_name_id_and_revision() -> None:
    spec = "base=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
    assert parse_model_spec(spec) == (
        "base",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    )
    assert parse_model_spec("ours=bobzhou0/repo@rev") == ("ours", "bobzhou0/repo", "rev")
    assert parse_model_spec(" tuned = bobzhou0/repo ") == ("tuned", "bobzhou0/repo", None)
    assert parse_model_spec("local=/models/lightning@refs/pr/1") == ("local", "/models/lightning", "refs/pr/1")
    parsed = parse_model_specs(["base=org/one@aaa", "ours=org/two"])
    assert [item[0] for item in parsed] == ["base", "ours"]
    assert parsed[1][2] is None


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ("org/model@rev", "name=id"),
        ("=org/model", "name=id"),
        ("base=", "empty model id"),
        ("base=org/model@", "empty revision"),
        ("ba se=org/model", "name=id"),
        ("base@name=org/model", "name=id"),
    ],
)
def test_model_spec_rejects_a_bad_shape(spec: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_model_spec(spec)


def test_model_names_must_be_unique() -> None:
    with pytest.raises(ValueError, match="repeat"):
        parse_model_specs(["base=org/one", "base=org/two@rev"])


def test_split_sample_is_deterministic() -> None:
    examples = [_item(question=f"Question {index}?") for index in range(10)]
    assert [item.uid for item in select_examples(examples, 5, 0)] == [
        item.uid for item in select_examples(examples, 5, 0)
    ]
    drawn = {tuple(item.uid for item in select_examples(examples, 5, seed)) for seed in range(8)}
    assert len(drawn) > 1
    chosen = select_examples(examples, 5, 1)
    assert len(chosen) == len({item.uid for item in chosen}) == 5
    with pytest.raises(ValueError, match="exceeds"):
        select_examples(examples, 11, 0)
    with pytest.raises(ValueError, match="positive"):
        select_examples(examples, 0, 0)
    with pytest.raises(ValueError, match="non-negative"):
        fresh_names(-1, 2)
    with pytest.raises(ValueError, match="non-negative"):
        select_examples(examples, 1, -1)


def test_refuses_an_output_directory_inside_the_repository() -> None:
    repo = Path(__file__).resolve().parents[3]
    with pytest.raises(ValueError, match="repository"):
        main(
            [
                "--model",
                "base=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
                "--item",
                str(repo / "missing-item.json"),
                "--out",
                str(repo / "probe-out"),
                "--seed",
                "0",
            ]
        )


def test_help_lists_the_model_spec(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    help_text = capsys.readouterr().out
    assert "name=id[@revision]" in help_text
    assert "--from-split" in help_text
    assert "--max-tokens" in help_text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
