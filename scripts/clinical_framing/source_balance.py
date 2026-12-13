"""Source-balanced selection of clinical examples: no source above :data:`MAX_SOURCE_SHARE` of the selection, equal
counts of each source's two polar golds, and ABSTAIN golds near :data:`ABSTAIN_SHARE` overall."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from scripts.clinical_framing.framing import Example

MAX_SOURCE_SHARE = 0.25
ABSTAIN_SHARE = 0.225
ABSTAIN_LABEL = "ABSTAIN"


def _pair_room(available: tuple[int, int], abstains: int, cap: int) -> int:
    return min(available[0], (cap - abstains) // 2)


def _abstain_key(available: tuple[int, int], abstains: int, cap: int) -> tuple[int, int, int]:
    """Placement order of one more abstain item: polar pairs it costs under the cap, then whether a costly item
    leaves the next one in the same source unavailable or costly too, then the source's abstain count."""
    rooms = [_pair_room(available, abstains + step, cap) for step in range(3)]
    cost = rooms[0] - rooms[1]
    follow = abstains + 2 <= min(available[1], cap) and rooms[1] == rooms[2]
    return cost, int(cost > 0 and not follow), abstains


def _limits(target: int) -> tuple[int, int]:
    """The per-source cap of ``target`` items and its abstain budget: the count nearest :data:`ABSTAIN_SHARE` of
    ``target`` that leaves an even polar remainder."""
    budget = round(ABSTAIN_SHARE * target)
    if (target - budget) % 2:
        budget += 1 if ABSTAIN_SHARE * target >= budget else -1
    return math.floor(MAX_SOURCE_SHARE * target), budget


def _allocate(available: Sequence[tuple[int, int]], target: int) -> list[tuple[int, int]]:
    """(polar pairs, abstain items) per source for ``target`` items under the per-source cap of ``target``, or a
    shorter allocation when none exists. Each item of the abstain budget (:func:`_limits`) goes where it costs the
    fewest polar pairs under the cap, then to the source holding the fewest (:func:`_abstain_key`), and pairs
    water-fill the smallest sources."""
    cap, budget = _limits(target)
    abstains = [0] * len(available)
    for _ in range(budget):
        open_sources = [s for s, (_, room) in enumerate(available) if abstains[s] < min(room, cap)]
        if not open_sources:
            break
        keys = {s: _abstain_key(available[s], abstains[s], cap) for s in open_sources}
        abstains[min(open_sources, key=keys.__getitem__)] += 1
    rooms = [_pair_room(source, count, cap) for source, count in zip(available, abstains, strict=True)]
    sizes = list(abstains)
    pairs = [0] * len(available)
    for _ in range((target - sum(abstains)) // 2):
        open_sources = [s for s, room in enumerate(rooms) if pairs[s] < room]
        if not open_sources:
            break
        source = min(open_sources, key=sizes.__getitem__)
        pairs[source] += 1
        sizes[source] += 2
    return list(zip(pairs, abstains, strict=True))


def select_balanced(examples: Sequence[Example], n: int, seed: int) -> list[Example]:
    """The largest selection of at most ``n`` examples in which every source (``Example.dataset``) holds at most
    :data:`MAX_SOURCE_SHARE` of the total and equal counts of its polar golds (``label_space[0]`` and
    ``label_space[1]``), with ABSTAIN golds drawn toward :data:`ABSTAIN_SHARE` of the total from the sources that
    have them; sources fill as equally as availability allows and ``seed`` picks the items. Raises ``ValueError``
    on fewer sources than the cap admits or on a source mixing polar label pairs."""
    by_source: dict[str, list[Example]] = {}
    for example in examples:
        by_source.setdefault(example.dataset, []).append(example)
    needed = math.ceil(1 / MAX_SOURCE_SHARE)
    if len(by_source) < needed:
        raise ValueError(
            f"the pool holds {len(by_source)} sources {sorted(by_source)}; MAX_SOURCE_SHARE {MAX_SOURCE_SHARE} "
            f"admits no selection from fewer than {needed}: add sources to the pool"
        )
    rng = random.Random(seed)
    classes = []
    for source in sorted(by_source):
        polar_pairs = {example.label_space[:2] for example in by_source[source]}
        if len(polar_pairs) != 1:
            raise ValueError(
                f"source {source} mixes polar label pairs {sorted(polar_pairs)}; give each its own dataset"
            )
        first, second = polar_pairs.pop()
        parts = [[example for example in by_source[source] if example.gold == gold] for gold in (first, second)]
        parts.append([example for example in by_source[source] if example.gold == ABSTAIN_LABEL])
        for part in parts:
            rng.shuffle(part)
        classes.append(parts)
    available = [(min(len(first), len(second)), len(abstain)) for first, second, abstain in classes]
    capacity = [2 * pairs + abstains for pairs, abstains in available]
    for target in range(min(n, sum(capacity)), 0, -1):
        cap, budget = _limits(target)
        abstain = min(budget, sum(min(cap, abstains) for _, abstains in available))
        polar = 2 * sum(min(pairs, cap // 2) for pairs, _ in available)
        if sum(min(cap, size) for size in capacity) < target or polar + abstain < target:
            continue
        allocation = _allocate(available, target)
        if sum(2 * pairs + abstains for pairs, abstains in allocation) == target:
            break
    else:
        allocation = [(0, 0)] * len(available)
    chosen: list[Example] = []
    for (first, second, abstain), (pairs, abstains) in zip(classes, allocation, strict=True):
        chosen += first[:pairs] + second[:pairs] + abstain[:abstains]
    return chosen
