"""Pool selection keeps every hard group, a seeded easy slice, and writes offline-GRPO rows."""

import json
import math
from pathlib import Path

import pytest

from scripts.clinical_framing.rollouts import (
    assemble_rollouts,
    build_rollout_rows,
    gold_probability_histogram,
    main,
    select_group_indices,
)


def test_selection_threshold_is_strict_and_the_easy_count_is_a_floor():
    threshold = 0.95
    just_below = math.nextafter(threshold, 0.0)
    kept = {"easy_threshold": threshold, "max_groups": None, "seed": 0}
    assert select_group_indices([just_below], easy_fraction=0.0, **kept) == [0]
    assert select_group_indices([threshold], easy_fraction=0.0, **kept) == []
    assert select_group_indices([threshold], easy_fraction=1.0, **kept) == [0]
    five_easy = [0.99, 0.99, 0.99, 0.99, 0.99]
    four_easy = five_easy[:4]
    assert len(select_group_indices(five_easy, easy_fraction=0.2, **kept)) == 1
    assert select_group_indices(four_easy, easy_fraction=0.2, **kept) == []
    mixed = [0.99, 0.1, 0.99]
    assert select_group_indices(mixed, easy_fraction=1.0, **kept) == [1, 0, 2]
    assert select_group_indices(mixed, easy_fraction=0.0, max_groups=10, seed=0, easy_threshold=threshold) == [1]


def test_selection_cap_prefers_hard_groups_and_does_not_depend_on_the_easy_draw():
    # Three hard groups fit under the cap, so every one of them is kept and the rest are easy.
    mixed = [0.1, 0.99, 0.1, 0.99, 0.1]
    capped = select_group_indices(mixed, easy_threshold=0.95, easy_fraction=1.0, max_groups=4, seed=2)
    assert capped[:3] == [0, 2, 4]
    assert len(capped) == 4
    assert capped[3] in (1, 3)
    # More hard groups than the cap: the kept set is a seeded hard subset, identical for every easy fraction.
    probabilities = [0.1] * 6 + [0.99] * 4
    over = {"easy_threshold": 0.95, "max_groups": 2, "seed": 3}
    chosen = select_group_indices(probabilities, easy_fraction=0.0, **over)
    assert chosen == select_group_indices(probabilities, easy_fraction=1.0, **over)
    assert len(chosen) == 2
    assert set(range(6)).issuperset(set(chosen))


def test_selection_is_deterministic_and_the_seed_changes_the_easy_subset():
    probabilities = [0.1, *([0.99] * 20)]
    kwargs = {"easy_threshold": 0.95, "easy_fraction": 0.25, "max_groups": None}
    assert select_group_indices(probabilities, seed=5, **kwargs) == select_group_indices(
        probabilities, seed=5, **kwargs
    )
    subsets = {tuple(select_group_indices(probabilities, seed=seed, **kwargs)) for seed in range(1, 9)}
    assert len(subsets) > 1
    for subset in subsets:
        assert subset[0] == 0


def test_selection_rejects_bad_arguments():
    with pytest.raises(ValueError, match="outside"):
        select_group_indices([-0.01], easy_threshold=0.95, easy_fraction=0.2, max_groups=None, seed=0)
    with pytest.raises(ValueError, match="positive"):
        select_group_indices([0.1], easy_threshold=0.95, easy_fraction=0.2, max_groups=0, seed=0)
    with pytest.raises(ValueError, match="easy_fraction"):
        select_group_indices([0.1], easy_threshold=0.95, easy_fraction=1.5, max_groups=None, seed=0)
    with pytest.raises(ValueError, match="non-negative"):
        select_group_indices([0.1], easy_threshold=0.95, easy_fraction=0.2, max_groups=None, seed=-1)


def test_gold_probability_histogram_closes_the_last_bin():
    histogram = gold_probability_histogram([0.0, 0.1, 0.95, 1.0])
    assert histogram["counts"] == [1, 1, 0, 0, 0, 0, 0, 0, 0, 2]
    assert histogram["edges"][0] == 0.0
    assert histogram["edges"][-1] == 1.0
    assert gold_probability_histogram([0.2, 0.4], n_bins=1)["counts"] == [2]


def test_assemble_rollouts_builds_offline_grpo_rows_and_the_summary():
    pool = [
        _pool("hard", "Keep the hard question.", 0),
        _pool("easy", "Skip most of these.", 0),
    ]
    rows, summary = assemble_rollouts(
        pool,
        [[0.0, 1.0], [0.99, 0.01]],
        [0.4, 0.8],
        easy_threshold=0.95,
        easy_fraction=0.0,
        max_groups=None,
        seed=11,
    )
    assert summary["n_pool"] == 2
    assert summary["n_selected"] == 1
    assert summary["n_hard_pool"] == 1
    assert summary["n_hard_selected"] == 1
    assert summary["n_easy_selected"] == 0
    assert summary["letter_mass_selected"] == {"mean": 0.4, "min": 0.4, "max": 0.4}
    assert summary["letter_mass_pool"]["mean"] == pytest.approx(0.6)
    assert summary["gold_probability_histogram_selected"]["counts"][0] == 1
    assert rows == build_rollout_rows(pool, [[0.0, 1.0], [0.99, 0.01]], [0])
    assert set(rows[0]) == {"prompt", "completions", "rewards"}
    assert rows[0]["prompt"] == [{"role": "user", "content": "Keep the hard question."}]
    assert rows[0]["completions"] == [
        [{"role": "assistant", "content": "A"}],
        [{"role": "assistant", "content": "B"}],
    ]
    assert rows[0]["rewards"][0] > rows[0]["rewards"][1]


def test_main_writes_an_empty_pool_without_a_model_and_refuses_the_repository(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "grpo_pool.jsonl").write_text("\n")
    out = tmp_path / "rows.jsonl"
    main(
        [
            "--data",
            str(data),
            "--model",
            "unused",
            "--out",
            str(out),
            "--seed",
            "4",
            "--easy-threshold",
            "0.95",
            "--easy-fraction",
            "0.2",
        ]
    )
    assert out.read_text(encoding="utf-8") == ""
    summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["n_pool"] == 0
    assert summary["n_selected"] == 0
    assert summary["letter_mass_pool"]["mean"] is None
    assert summary["model"] == "unused"
    assert summary["seed"] == 4
    (data / "grpo_pool.jsonl").write_text('{"uid":"x","messages":[{"role":"user","content":"Q"}],"letters":["A"]}\n')
    with pytest.raises(ValueError, match="gold_index"):
        main(["--data", str(data), "--model", "unused", "--out", str(tmp_path / "bad.jsonl"), "--seed", "1"])
    repo_out = Path(__file__).resolve().parents[3] / "clinical-framing-should-not-write.jsonl"
    try:
        with pytest.raises(ValueError, match="repository"):
            main(["--data", str(data), "--model", "unused", "--out", str(repo_out), "--seed", "1"])
        assert not repo_out.exists()
    finally:
        if repo_out.exists():
            repo_out.unlink()


def _pool(uid: str, content: str, gold_index: int) -> dict[str, object]:
    return {
        "uid": uid,
        "messages": [{"role": "user", "content": content}],
        "letters": ["A", "B"],
        "gold_index": gold_index,
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
