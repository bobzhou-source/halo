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
configs:
- config_name: default
  data_files:
{data_files}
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
configs:
- config_name: default
  data_files:
{data_files}
---
# Chronological forecasting train set

{competition}

{counts}

- `questions`: training questions from `{source}` (revision `{source_revision}`) with pre-due-date evidence.
- `offline_main`: Halo offline GRPO rows (`prompt`, `completions`, `rewards`, `reasoning_effort`), eight
  `{base}` completions per question scored by the clamped log score of the true outcome, ties ranked by the
  integrity terms.
- `offline_permuted`: the same completions scored against outcomes permuted across questions, the falsification
  control.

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


def _write_parquet(rows: list[dict], path: Path) -> None:
    pq.write_table(pa.Table.from_pylist(rows), path)


def _data_files(splits: dict[str, list[dict]]) -> str:
    return "\n".join(f"  - split: {name}\n    path: data/{name}.parquet" for name in splits)


def _counts(splits: dict[str, list[dict]]) -> str:
    return "\n".join(f"- `{name}`: {len(rows):,} rows" for name, rows in splits.items())


def _upload_dataset(api: HfApi, repo: str, splits: dict[str, list[dict]], card: str) -> None:
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        (root / "data").mkdir()
        for name, rows in splits.items():
            _write_parquet(rows, root / "data" / f"{name}.parquet")
        (root / "README.md").write_text(card, encoding="utf-8")
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=root, commit_message="Upload splits")
    logger.info(f"uploaded {repo}: {', '.join(f'{k}={len(v)}' for k, v in splits.items())}")


def publish_datasets(api: HfApi, splits_dir: Path, rollouts_dir: Path, owner: str) -> dict[str, str]:
    """Create or update the private eval and train dataset repos; returns their ids."""
    eval_splits = {name: read_jsonl(splits_dir / f"{name}.jsonl") for name in EVAL_SPLITS}
    train_splits = {
        "questions": read_jsonl(splits_dir / "train_rl.jsonl"),
        "offline_main": read_jsonl(rollouts_dir / "train-rl-main.jsonl"),
        "offline_permuted": read_jsonl(rollouts_dir / "train-rl-permuted.jsonl"),
    }
    repos = {"eval": f"{owner}/muse-glimmer-forecasting-eval", "train": f"{owner}/muse-glimmer-forecasting-train"}
    shared = {"competition": COMPETITION_LINE, "source": DATASET_ID, "source_revision": DATASET_REVISION}
    _upload_dataset(
        api,
        repos["eval"],
        eval_splits,
        _EVAL_CARD.format(data_files=_data_files(eval_splits), counts=_counts(eval_splits), **shared),
    )
    _upload_dataset(
        api,
        repos["train"],
        train_splits,
        _TRAIN_CARD.format(
            data_files=_data_files(train_splits), counts=_counts(train_splits), base=BASE_MODEL, **shared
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
