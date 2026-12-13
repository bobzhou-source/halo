"""Private Hub repos for the forecasting submission: the eval and train datasets and the trained adapter.

``python -m forecasting.publish datasets --splits DIR --rollouts DIR --owner bobzhou0``
``python -m forecasting.publish search-train --archive DIR --rollouts DIR --owner bobzhou0``
``python -m forecasting.publish search-eval --archive DIR --owner bobzhou0``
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
SEARCH_EVAL_SPLITS = ("dev", "fresh")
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

_SEARCH_ARCHIVE_NOTE = """Each question carries `docs`, its cached search archive: up to eight articles (Tavily and Firecrawl news
search, page fetches and Firecrawl scrapes) with a verified publication date before `forecast_due_date`, no
modification date on or after it, no day or month on or after it in the URL, title or stored text, and no later year
in the URL or title. Market, social and encyclopedia domains are excluded. The agent reads them through
`web_search` (BM25) and `fetch_page` (`forecasting/search_env.py`)."""

_SEARCH_EVAL_CARD = """---
license: other
task_categories: [text-classification]
language: [en]
tags: [forecasting, calibration, retrieval, halo-competition]
{configs}
---
# Chronological forecasting eval with a dated search archive

{competition}

{counts}

- `dev`: a fixed 200 of the `dev` questions of `{eval_repo}`; `fresh`: all of its `fresh` questions.

{archive}

Score with `python -m forecasting.eval --data <split file> --split fresh --search --seeds 0 1 2 --out DIR`.
"""

_SEARCH_TRAIN_CARD = """---
license: other
tags: [forecasting, calibration, retrieval, offline-grpo, halo-competition]
{configs}
---
# Forecasting with a dated search archive: train set

{competition}

{counts}

- `archive` config: training questions, each resolved before every eval question's due date. They carry no `docs`:
  the agent searched the shared CC-NEWS archive (`forecasting/news_archive.py`), which returns only articles crawled
  before the question's `forecast_due_date`.
- `offline` config, `main` split: Halo offline GRPO rows (`prompt`, `completions`, `rewards`, `reasoning_effort`,
  `tools`) from groups of {episodes} whole `{base}` episodes with the `web_search` and `fetch_page` tools. Each
  completion is one episode from the question to the final answer (assistant turns, tool replies and any final-answer
  nudge; training learns only the assistant turns), rewarded with a strictly proper Brier plus clipped log score of
  the true outcome, minus 0.20 when a safety ceiling forced the answer and 0.02 per tool call past eight; a missing
  forecast scores -2.
- `offline` config, `permuted` split: the same completions scored against outcomes permuted across questions, the
  falsification control.
"""

_ADAPTER_CARD = """---
base_model: {base}
library_name: peft
tags: [forecasting, calibration, offline-grpo, lora, halo-competition]
---
# Muse-Glimmer-30B forecasting LoRA

{competition}

A rank-{rank} LoRA on `{base}` (revision `{base_revision}`), trained with Halo offline GRPO on `{train_repo}`. This
upload is {export}. Prompt format, the search agent and scoring: `forecasting/prompts.py`, `forecasting/agent.py`
and `forecasting/eval.py` in the submission's Halo fork.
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


def publish_search_train(api: HfApi, archive_dir: Path, rollouts_dir: Path, owner: str) -> str:
    """Create or update the private archive-search train repo; returns its id."""
    configs = {
        "archive": {"train": read_jsonl(archive_dir / "train.jsonl")},
        "offline": {
            "main": read_jsonl(rollouts_dir / "train-v3-main.jsonl"),
            "permuted": read_jsonl(rollouts_dir / "train-v3-permuted.jsonl"),
        },
    }
    repo = f"{owner}/muse-glimmer-forecasting-search-train"
    card = _SEARCH_TRAIN_CARD.format(
        configs=_configs_yaml(configs),
        counts=_counts(configs),
        base=BASE_MODEL,
        episodes=len(configs["offline"]["main"][0]["completions"]),
        competition=COMPETITION_LINE,
    )
    _upload_dataset(api, repo, configs, card)
    return repo


def publish_search_eval(api: HfApi, archive_dir: Path, owner: str) -> str:
    """Create or update the private archive-search eval repo; returns its id."""
    configs = {"default": {name: read_jsonl(archive_dir / f"{name}.jsonl") for name in SEARCH_EVAL_SPLITS}}
    repo = f"{owner}/muse-glimmer-forecasting-search-eval"
    card = _SEARCH_EVAL_CARD.format(
        configs=_configs_yaml(configs),
        counts=_counts(configs),
        eval_repo=f"{owner}/muse-glimmer-forecasting-eval",
        archive=_SEARCH_ARCHIVE_NOTE,
        competition=COMPETITION_LINE,
    )
    _upload_dataset(api, repo, configs, card)
    return repo


def publish_adapter(api: HfApi, path: Path, repo: str, train_repo: str, export: str) -> str:
    """Create or update the private adapter repo from a saved PEFT directory; ``export`` says which weights these
    are on the card. Returns the repo id."""
    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{path} holds no adapter_config.json: pass the run's output_dir or a checkpoint.")
    api.create_repo(repo, private=True, exist_ok=True)
    card = _ADAPTER_CARD.format(
        rank=json.loads(config_path.read_text(encoding="utf-8"))["r"],
        base=BASE_MODEL,
        base_revision=BASE_REVISION,
        train_repo=train_repo,
        export=export,
        competition=COMPETITION_LINE,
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
    search_train = commands.add_parser("search-train")
    search_train.add_argument("--archive", type=Path, required=True)
    search_train.add_argument("--rollouts", type=Path, required=True)
    search_train.add_argument("--owner", required=True)
    search_eval = commands.add_parser("search-eval")
    search_eval.add_argument("--archive", type=Path, required=True)
    search_eval.add_argument("--owner", required=True)
    adapter = commands.add_parser("adapter")
    adapter.add_argument("--path", type=Path, required=True)
    adapter.add_argument("--repo", required=True)
    adapter.add_argument("--train-repo", required=True)
    adapter.add_argument("--export", required=True, help="which weights these are, e.g. 'the raw adapter at step 60'")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api = HfApi()
    if args.command == "datasets":
        logger.info(json.dumps(publish_datasets(api, args.splits, args.rollouts, args.owner)))
    elif args.command == "search-train":
        logger.info(json.dumps({"train": publish_search_train(api, args.archive, args.rollouts, args.owner)}))
    elif args.command == "search-eval":
        logger.info(json.dumps({"eval": publish_search_eval(api, args.archive, args.owner)}))
    else:
        adapter_repo = publish_adapter(api, args.path, args.repo, args.train_repo, args.export)
        logger.info(json.dumps({"adapter": adapter_repo}))


if __name__ == "__main__":
    main()
