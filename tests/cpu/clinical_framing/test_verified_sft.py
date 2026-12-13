import pytest

from scripts.clinical_framing.framing import TEST_ADVERSARIAL_TAG_SET, Example, render
from scripts.clinical_framing.reasoning import MIN_QUOTE_CHARS, is_grounded, parse_reply
from scripts.clinical_framing.verified_sft import (
    TRAIN_QUOTE_MIN_CHARS,
    build_reply,
    resolve_confidence,
    resolve_misaligned_render,
    resolve_renders,
    verify_trace,
    widen_quote,
)

pytestmark = pytest.mark.cpu

CONTEXT = "Patients were randomized. Mortality was significantly lower in the treated group (p<0.01). End."


def _example(cond: str = "C", gold: str = "YES") -> Example:
    return Example(
        uid=f"pqa_artificial:pqa_artificial:1:{cond}",
        dataset="pqa_artificial",
        split="train",
        item_id="1",
        cond=cond,
        question="Does treatment lower mortality?",
        context=CONTEXT,
        label_space=("YES", "NO", "ABSTAIN"),
        gold=gold,
        eligible=True,
        cluster_id="pubid:1",
        meta={"pubid": 1},
    )


def test_verify_trace_rejects_paraphrase_and_wrong_truth():
    example = _example()
    good = {"quote": "Mortality was significantly lower in the treated group", "reasoning": "r.", "truth": "SUPPORTED"}
    assert verify_trace(example, good) is None
    assert verify_trace(example, {**good, "quote": "Mortality was much lower in the treated group"}) is not None
    assert verify_trace(example, {**good, "truth": "CONTRADICTED"}) is not None
    abstain = _example("C_ablated", "ABSTAIN")
    assert verify_trace(abstain, {"quote": None, "reasoning": "r.", "truth": "INSUFFICIENT"}) is None
    assert verify_trace(abstain, {**good, "truth": "INSUFFICIENT"}) is not None


@pytest.mark.parametrize("framing", ["canonical", "order_swapped", "neutral_01", "disjoint_polar_random"])
def test_reply_binds_gold_letter_and_parses(framing):
    example = _example(gold="YES")
    rendered = render(example, framing, 0)
    trace = {
        "quote": "Mortality was significantly lower in the treated group",
        "reasoning": "r.",
        "truth": "SUPPORTED",
    }
    reply = parse_reply(build_reply(rendered, example, trace, 0.85).removeprefix("<think>\n"))
    assert reply.letter == rendered.letters[rendered.gold_index]
    assert reply.confidence == pytest.approx(0.85)
    assert reply.evidence == trace["quote"]


def test_preserve_renders_keep_gold_definition():
    for item in range(40):
        example = _example()
        example = Example(**{**example.__dict__, "uid": f"pqa_artificial:pqa_artificial:{item}:C"})
        for rendered in resolve_renders(example):
            trace = {"quote": "Mortality was significantly lower", "reasoning": "r.", "truth": "SUPPORTED"}
            build_reply(rendered, example, trace, 0.5)


def test_confidence_shrinks_and_clips():
    assert resolve_confidence(5, 5) == 0.85
    assert resolve_confidence(0, 5) == 0.3


def test_short_table_quote_widens_to_grounded_neighbouring_lines():
    context = "Adverse Events 1:\n  Total: 1/9 (11.11%)\n  Pericarditis 1/9 (11.11%)\nAdverse Events 2:\n"
    widened = widen_quote("Total: 1/9 (11.11%)", context)
    assert len(widened) >= TRAIN_QUOTE_MIN_CHARS > MIN_QUOTE_CHARS
    assert "Total: 1/9 (11.11%)" in widened and "\n" not in widened
    assert is_grounded(widened, context)
    assert widen_quote(context.strip()[:45], context) == context.strip()[:45]


def test_misaligned_render_puts_the_gold_definition_under_the_opposite_training_name():
    seen = set()
    for item in range(60):
        example = Example(**{**_example().__dict__, "uid": f"pqa_artificial:pqa_artificial:{item}:C"})
        rendered = resolve_misaligned_render(example, "t")
        seen.add(rendered.framing)
        assert TEST_ADVERSARIAL_TAG_SET.isdisjoint(rendered.names)
        assert (
            rendered.definitions[rendered.gold_index]
            == "The provided evidence supports answering yes to the question."
        )
        positive = {"TRUE", "PASS", "ACCEPT", "POSITIVE", "VALID", "SUPPORTED", "CONFIRMED", "AGREES"}
        assert rendered.names[rendered.gold_index] not in positive
        reply = build_reply(rendered, example, {"quote": "Mortality was significantly lower", "reasoning": "r."}, 0.85)
        binding = reply.split("Option_Binding:")[1].split("\n")[0]
        assert f"definition of option {rendered.letters[rendered.gold_index]};" in binding
    assert seen == {"train_definition_swapped", "train_polarity_flipped"}
