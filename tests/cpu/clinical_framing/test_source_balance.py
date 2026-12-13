import itertools
import math
import random
from collections import Counter

import pytest

from scripts.clinical_framing.framing import Example
from scripts.clinical_framing.source_balance import ABSTAIN_SHARE, MAX_SOURCE_SHARE, select_balanced

# source -> [(gold, label space, count)]; skewed sizes, a 2-label source, a tiny one, and two holding ABSTAIN golds,
# one of them mixing 2-label polar items with 3-label ABSTAIN items.
POOL = {
    "big": [("YES", ("YES", "NO", "ABSTAIN"), 1600), ("NO", ("YES", "NO", "ABSTAIN"), 300)]
    + [("ABSTAIN", ("YES", "NO", "ABSTAIN"), 100)],
    "nli": [
        ("ENTAILMENT", ("ENTAILMENT", "CONTRADICTION"), 400),
        ("CONTRADICTION", ("ENTAILMENT", "CONTRADICTION"), 251),
    ],
    "tiny": [("YES", ("YES", "NO"), 25), ("NO", ("YES", "NO"), 15)],
    "mixed": [("YES", ("YES", "NO"), 300), ("NO", ("YES", "NO"), 300), ("ABSTAIN", ("YES", "NO", "ABSTAIN"), 400)],
    "mid": [("YES", ("YES", "NO"), 250), ("NO", ("YES", "NO"), 250)],
}


def _pool(sources=POOL) -> list[Example]:
    examples = []
    for source, parts in sources.items():
        for gold, space, count in parts:
            for index in range(count):
                examples.append(
                    Example(
                        uid=f"{source}:{gold}:{index}",
                        dataset=source,
                        split="train",
                        item_id=f"{gold}{index}",
                        cond="C",
                        question="q",
                        context="c",
                        label_space=space,
                        gold=gold,
                        eligible=True,
                        cluster_id=f"{gold}{index}",
                        meta={},
                    )
                )
    return examples


def _check_laws(selection: list[Example]) -> Counter[str]:
    total = len(selection)
    per_source = Counter(example.dataset for example in selection)
    assert all(count <= math.floor(MAX_SOURCE_SHARE * total) for count in per_source.values()), per_source
    for source in per_source:
        golds = Counter(example.gold for example in selection if example.dataset == source)
        space = next(example.label_space for example in selection if example.dataset == source)
        assert golds[space[0]] == golds[space[1]], (source, golds)
    assert len({example.uid for example in selection}) == total
    return per_source


@pytest.mark.parametrize("n", [200, 601, 1200])
@pytest.mark.parametrize("seed", [1, 2])
def test_selection_holds_the_source_cap_polar_parity_and_abstain_share(n, seed):
    selection = select_balanced(_pool(), n, seed)
    assert len(selection) == n
    _check_laws(selection)
    abstain = sum(example.gold == "ABSTAIN" for example in selection) / n
    assert 0.20 <= abstain <= 0.25 and abstain == pytest.approx(ABSTAIN_SHARE, abs=0.01)


def test_small_sources_take_everything_and_the_rest_share_equally():
    per_source = _check_laws(select_balanced(_pool(), 1200, 1))
    assert per_source["tiny"] == 30
    others = [count for source, count in per_source.items() if source != "tiny"]
    assert max(others) - min(others) <= 2


def test_an_oversized_request_returns_the_largest_lawful_selection():
    selection = select_balanced(_pool(), 5000, 1)
    per_source = _check_laws(selection)
    # The largest T with sum(min(floor(T/4), capacity)) >= T is 2064: big and mixed at the cap of 516, nli and mid
    # at their polar pairs (502, 500), tiny at its 15 pairs.
    assert len(selection) == 2064
    assert per_source == {"big": 516, "mixed": 516, "nli": 502, "mid": 500, "tiny": 30}
    assert 0.20 <= sum(example.gold == "ABSTAIN" for example in selection) / len(selection) <= 0.25


def _lawful_maximum(available: list[tuple[int, int]]) -> int:
    """Brute force: the largest total over every (pairs, abstains) allocation that keeps each source under the cap
    and draws the abstain budget nearest ABSTAIN_SHARE with an even polar remainder, or all abstain items it can."""
    best = 0
    for allocation in itertools.product(*[itertools.product(range(p + 1), range(a + 1)) for p, a in available]):
        total = sum(2 * pairs + abstains for pairs, abstains in allocation)
        cap = math.floor(MAX_SOURCE_SHARE * total)
        if any(2 * pairs + abstains > cap for pairs, abstains in allocation):
            continue
        budget = round(ABSTAIN_SHARE * total)
        if (total - budget) % 2:
            budget += 1 if ABSTAIN_SHARE * total >= budget else -1
        drawable = min(budget, sum(min(a, cap) for _, a in available))
        if sum(abstains for _, abstains in allocation) == drawable:
            best = max(best, total)
    return best


def test_an_oversized_request_matches_the_brute_force_maximum():
    rng = random.Random(0)
    maxima = set()
    for _ in range(20):
        count = rng.choice([4, 5])
        most = 3 if count == 4 else 2
        sizes = [
            (rng.randint(1, most), rng.randint(0, most), rng.choice([0, rng.randint(1, most)])) for _ in range(count)
        ]
        sources = {
            f"s{index}": [("YES", ("YES", "NO", "ABSTAIN"), yes), ("NO", ("YES", "NO", "ABSTAIN"), no)]
            + [("ABSTAIN", ("YES", "NO", "ABSTAIN"), abstain)]
            for index, (yes, no, abstain) in enumerate(sizes)
        }
        selection = select_balanced(_pool(sources), 1000, 1)
        _check_laws(selection)
        assert len(selection) == _lawful_maximum([(min(yes, no), abstain) for yes, no, abstain in sizes]), sizes
        maxima.add(len(selection))
    assert len(maxima - {0}) >= 3


def test_selection_is_deterministic_per_seed_and_differs_across_seeds():
    pool = _pool()
    first = [example.uid for example in select_balanced(pool, 600, 3)]
    assert first == [example.uid for example in select_balanced(pool, 600, 3)]
    assert set(first) != {example.uid for example in select_balanced(pool, 600, 4)}


@pytest.mark.parametrize("sources", [["big", "nli"], ["big", "nli", "mixed"]])
def test_fewer_sources_than_the_cap_admits_raise(sources):
    with pytest.raises(ValueError, match="MAX_SOURCE_SHARE"):
        select_balanced(_pool({source: POOL[source] for source in sources}), 100, 1)


def test_a_source_mixing_polar_label_pairs_raises():
    sources = {**POOL, "mid": [("YES", ("YES", "NO"), 10), ("ENTAILMENT", ("ENTAILMENT", "CONTRADICTION"), 10)]}
    with pytest.raises(ValueError, match="mixes polar label pairs"):
        select_balanced(_pool(sources), 100, 1)
