"""Private Hub repos for the forecasting submission: the eval and train datasets and the trained adapter.

``python -m forecasting.publish datasets --splits DIR --rollouts DIR --owner bobzhou0``
``python -m forecasting.publish adapter --path DIR --repo bobzhou0/NAME``

Every repo is created private; making one public is a separate, deliberate step.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from forecasting.data import DATASET_ID, DATASET_REVISION
from forecasting.generate import read_jsonl

logger = logging.getLogger(__name__)

BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
EVAL_SPLITS = ("dev", "test", "fresh")
COMPETITION_LINE = "Built for the White Circle Halo Competition (track `ft-meta`), trained with Halo."

_EVAL_CARD = """---
license: other
task_categories: [text-classification]
language: [en]
tags: [forecasting, calibration, halo-competition]
{configs}
---
# Chronological forecasting eval

{competition}

Binary questions with a forecast due date after every training question's due date:

{counts}

- `dev` and `test` come from `{source}` (revision `{source_revision}`), held out by forecast due date.
- `fresh` holds Manifold Markets questions resolved after the base model's release, from the public Manifold API.
- `evidence` holds web search snippets published before `forecast_due_date` (Firecrawl search), empty where none passed
  the date filter.
- Contamination audit against the training questions: 0 exact, 0 near (char 5-gram Jaccard >= 0.69) and 0 same-event
  (date-masked Jaccard >= 0.80) matches.

Score with `python -m forecasting.eval --data <this repo> --split test --seeds 0 1 2 --out DIR`.
"""

_TRAIN_CARD = """---
license: other
tags: [forecasting, calibration, offline-grpo, halo-competition]
{configs}
---
# Chronological forecasting train set

{competition}

{counts}

- `questions` config: training questions from `{source}` (revision `{source_revision}`) with pre-due-date evidence.
- `offline` config, `main` split: Halo offline GRPO rows (`prompt`, `completions`, `rewards`, `reasoning_effort`),
  eight `{base}` completions per question scored by the clamped log score of the true outcome, ties ranked by an LLM
  judge (`anthropic/claude-haiku-5.5` via OpenRouter, outcome hidden) grading the reasoning for grounding in the
  evidence, base rates, coherence and consistency with the stated probability.
- `offline` config, `permuted` split: the same completions scored against outcomes permuted across questions, the
  falsification control.

Every training question's forecast due date precedes every eval question's.
"""

_ADAPTER_CARD = """---
base_model: {base}
library_name: peft
tags: [forecasting, calibration, offline-grpo, lora, halo-competition]
---
# Muse-Glimmer-30B forecasting LoRA

{competition}

A rank-64 LoRA on `{base}` (revision `{base_revision}`), trained with Halo offline GRPO on `{train_repo}` and
exported as the Polyak EMA (decay 0.995) of the trained weights. Prompt format and scoring:
`forecasting/prompts.py` and `forecasting/eval.py` in the submission's Halo fork.
"""


def _aligned(rows: list[dict], columns: list[str]) -> list[dict]:
    return [{column: row.get(column) for column in columns} for row in rows]


def _configs_yaml(configs: dict[str, dict[str, list[dict]]]) -> str:
    lines = ["configs:"]
    for config, splits in configs.items():
        lines += [f"- config_name: {config}", "  data_files:"]
        lines += [f"  - split: {split}\n    path: data/{config}/{split}.parquet" for split in splits]
    return "\n".join(lines)


def _counts(configs: dict[str, dict[str, list[dict]]]) -> str:
    return "\n".join(
        f"- `{config}` / `{split}`: {len(rows):,} rows"
        for config, splits in configs.items()
        for split, rows in splits.items()
    )


def _upload_dataset(api: HfApi, repo: str, configs: dict[str, dict[str, list[dict]]], card: str) -> None:
    """Splits of one config share a schema, so a column only some splits carry is null in the others."""
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        for config, splits in configs.items():
            columns = sorted({column for rows in splits.values() for row in rows for column in row})
            schema = pa.Table.from_pylist([row for rows in splits.values() for row in _aligned(rows, columns)]).schema
            (root / "data" / config).mkdir(parents=True)
            for split, rows in splits.items():
                table = pa.Table.from_pylist(_aligned(rows, columns), schema=schema)
                pq.write_table(table, root / "data" / config / f"{split}.parquet")
        (root / "README.md").write_text(card, encoding="utf-8")
        api.upload_folder(
            repo_id=repo,
            repo_type="dataset",
            folder_path=root,
            commit_message="Upload splits",
            delete_patterns="data/**",
        )
    logger.info(f"uploaded {repo}: {_counts(configs).replace(chr(10), ', ')}")


def publish_datasets(api: HfApi, splits_dir: Path, rollouts_dir: Path, owner: str) -> dict[str, str]:
    """Create or update the private eval and train dataset repos; returns their ids."""
    eval_configs = {"default": {name: read_jsonl(splits_dir / f"{name}.jsonl") for name in EVAL_SPLITS}}
    train_configs = {
        "questions": {"train": read_jsonl(splits_dir / "train_rl.jsonl")},
        "offline": {
            "main": read_jsonl(rollouts_dir / "train-rl-main.jsonl"),
            "permuted": read_jsonl(rollouts_dir / "train-rl-permuted.jsonl"),
        },
    }
    repos = {"eval": f"{owner}/muse-glimmer-forecasting-eval", "train": f"{owner}/muse-glimmer-forecasting-train"}
    shared = {"competition": COMPETITION_LINE, "source": DATASET_ID, "source_revision": DATASET_REVISION}
    _upload_dataset(
        api,
        repos["eval"],
        eval_configs,
        _EVAL_CARD.format(configs=_configs_yaml(eval_configs), counts=_counts(eval_configs), **shared),
    )
    _upload_dataset(
        api,
        repos["train"],
        train_configs,
        _TRAIN_CARD.format(
            configs=_configs_yaml(train_configs), counts=_counts(train_configs), base=BASE_MODEL, **shared
        ),
    )
    return repos


def publish_adapter(api: HfApi, path: Path, repo: str, train_repo: str) -> str:
    """Create or update the private adapter repo from a saved PEFT directory; returns its id."""
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"{path} holds no adapter_config.json: pass the run's output_dir or a checkpoint.")
    api.create_repo(repo, private=True, exist_ok=True)
    card = _ADAPTER_CARD.format(
        base=BASE_MODEL, base_revision=BASE_REVISION, train_repo=train_repo, competition=COMPETITION_LINE
    )
    api.upload_folder(
        repo_id=repo,
        folder_path=path,
        allow_patterns=["adapter_config.json", "adapter_model.safetensors", "chat_template.jinja", "tokenizer*"],
        commit_message="Upload adapter",
    )
    api.upload_file(repo_id=repo, path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md")
    logger.info(f"uploaded {repo} from {path}")
    return repo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("datasets")
    data.add_argument("--splits", type=Path, required=True)
    data.add_argument("--rollouts", type=Path, required=True)
    data.add_argument("--owner", required=True)
    adapter = commands.add_parser("adapter")
    adapter.add_argument("--path", type=Path, required=True)
    adapter.add_argument("--repo", required=True)
    adapter.add_argument("--train-repo", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api = HfApi()
    if args.command == "datasets":
        logger.info(json.dumps(publish_datasets(api, args.splits, args.rollouts, args.owner)))
    else:
        logger.info(json.dumps({"adapter": publish_adapter(api, args.path, args.repo, args.train_repo)}))


if __name__ == "__main__":
    main()
