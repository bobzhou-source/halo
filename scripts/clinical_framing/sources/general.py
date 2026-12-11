"""GSM8K and IFEval slices for the reasoning eval.

``--out`` receives ``general/gsm8k.jsonl`` (a fixed-seed sample of the openai/gsm8k main test split), ``general/ifeval.jsonl`` (prompts whose instructions are all implemented) and ``general/SOURCES.json`` (MIT and Apache-2.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from scripts.clinical_framing.framing import write_json, write_jsonl
from scripts.clinical_framing.ifeval_checks import INSTRUCTION_IDS

GSM8K_REPO = "openai/gsm8k"
GSM8K_FILE = "main/test-00000-of-00001.parquet"
GSM8K_SAMPLE_SEED = 0
GSM8K_SAMPLE_SIZE = 250
IFEVAL_REPO = "google/IFEval"
IFEVAL_FILE = "ifeval_input_data.jsonl"

_SOURCES = {
    "gsm8k": {
        "license": "MIT",
        "source": GSM8K_REPO,
        "config": "main",
        "split": "test",
        "sample_size": GSM8K_SAMPLE_SIZE,
        "sample_seed": GSM8K_SAMPLE_SEED,
        "evidence": "https://github.com/openai/grade-school-math/blob/master/LICENSE",
    },
    "ifeval": {
        "license": "Apache-2.0",
        "source": IFEVAL_REPO,
        "file": IFEVAL_FILE,
        "evidence": "https://huggingface.co/datasets/google/IFEval",
    },
}


def select_gsm8k_row_indices(n_rows: int, k: int, seed: int = GSM8K_SAMPLE_SEED) -> list[int]:
    """``k`` test-row indices, ranked by sha256 of ``seed:index`` and returned in increasing index order."""
    if k < 1:
        raise ValueError("sample size must be positive")
    if n_rows < k:
        raise ValueError(f"sample size {k} exceeds {n_rows} gsm8k test rows")
    ranked = sorted(range(n_rows), key=lambda index: hashlib.sha256(f"{seed}:{index}".encode()).hexdigest())
    return sorted(ranked[:k])


def parse_gsm8k_gold(answer: str) -> str:
    """The number after the last ``####``, with thousands separators removed."""
    if "####" not in answer:
        raise ValueError("gsm8k answer has no #### marker")
    number = answer.split("####")[-1].strip().replace(",", "")
    if number == "":
        raise ValueError("gsm8k answer is not a number")
    float(number)
    return number


def select_ifeval_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows whose instruction ids are all in :data:`INSTRUCTION_IDS`, in input order."""
    kept: list[dict[str, Any]] = []
    for row in rows:
        instruction_ids = [str(instruction_id) for instruction_id in row["instruction_id_list"]]
        if instruction_ids and set(instruction_ids) <= INSTRUCTION_IDS:
            kept.append(
                {
                    "key": row["key"],
                    "prompt": row["prompt"],
                    "instruction_id_list": instruction_ids,
                    "kwargs": list(row["kwargs"]),
                }
            )
    return kept


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_gsm8k_rows(
    questions: Sequence[str], answers: Sequence[str], k: int = GSM8K_SAMPLE_SIZE
) -> list[dict[str, str]]:
    """The sampled GSM8K rows. ``id`` is the test-split index."""
    if len(questions) != len(answers):
        raise ValueError("gsm8k questions and answers differ in length")
    return [
        {"id": str(index), "question": questions[index], "answer": parse_gsm8k_gold(answers[index])}
        for index in select_gsm8k_row_indices(len(questions), k)
    ]


def write_general_slice(out: Path, *, k: int = GSM8K_SAMPLE_SIZE) -> dict[str, int]:
    """Download the two source files and write ``general/`` under ``out``. Returns the row counts."""
    gsm8k_path = Path(hf_hub_download(repo_id=GSM8K_REPO, filename=GSM8K_FILE, repo_type="dataset"))
    table = pq.read_table(gsm8k_path, columns=["question", "answer"])
    questions = table.column("question").to_pylist()
    answers = table.column("answer").to_pylist()
    gsm8k_rows = build_gsm8k_rows(questions, answers, k)
    ifeval_path = Path(hf_hub_download(repo_id=IFEVAL_REPO, filename=IFEVAL_FILE, repo_type="dataset"))
    ifeval_rows = select_ifeval_rows(_read_jsonl(ifeval_path))
    destination = out / "general"
    write_jsonl(destination / "gsm8k.jsonl", gsm8k_rows)
    write_jsonl(destination / "ifeval.jsonl", ifeval_rows)
    write_json(destination / "SOURCES.json", _SOURCES)
    return {"gsm8k": len(gsm8k_rows), "ifeval": len(ifeval_rows)}


def main(argv: list[str] | None = None) -> None:
    """Write the GSM8K sample and the covered IFEval prompts under ``--out/general``."""
    parser = argparse.ArgumentParser(prog="python -m scripts.clinical_framing.sources.general")
    parser.add_argument("--out", type=Path, required=True, help="directory that receives general/")
    args = parser.parse_args(argv)
    counts = write_general_slice(args.out)
    print(f"general/gsm8k.jsonl: {counts['gsm8k']} items (seed {GSM8K_SAMPLE_SEED})")
    print(f"general/ifeval.jsonl: {counts['ifeval']} items")
    print("general/SOURCES.json: GSM8K MIT, IFEval Apache-2.0")


if __name__ == "__main__":
    main()
