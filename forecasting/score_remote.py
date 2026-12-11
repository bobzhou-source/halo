"""Modal CPU app ``ftmeta-score``: White Circle policies and one secondary reward term at a time over rollouts.

Each completion is scored as its own one-completion row so a dropped row maps back to ``(id, completion_index)``.
Telemetry (calls, failures, latency, provider spend) is appended to ``DATA_ROOT/telemetry/<provider>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal
import requests
import whitecircle
import yaml
from dotenv import dotenv_values

from forecasting.data import DATA_ROOT
from forecasting.prompts import REASONING_EFFORT, build_messages
from forecasting.rewards import build_offline_grpo_rows, merge_secondary_scores, tied_completion_indices

APP_NAME = "ftmeta-score"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = "/ftmeta"
TELEMETRY_DIR = DATA_ROOT / "telemetry"
CONFIGS = {
    "whitecircle": REPO_ROOT / "forecasting" / "configs" / "score-whitecircle.yaml",
    "judge": REPO_ROOT / "forecasting" / "configs" / "score-judge.yaml",
}
TELEMETRY_NAMES = {"whitecircle": "whitecircle", "judge": "openrouter"}
# White Circle's per-second event limit is per project, so parallel containers only trade throughput for retries.
DEFAULT_SHARDS = {"whitecircle": 1, "judge": 4}
SHARD_TIMEOUT_S = 3 * 60 * 60
CPU_PER_SHARD = 2.0
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
# Provider usage counters settle a few seconds after the last request.
USAGE_SETTLE_S = 20.0

_IGNORE = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .pip_install("python-dotenv")
    .add_local_dir(REPO_ROOT / "halo", f"{REMOTE_ROOT}/halo", ignore=_IGNORE)
    .add_local_dir(REPO_ROOT / "scripts", f"{REMOTE_ROOT}/scripts", ignore=_IGNORE)
    .add_local_python_source("forecasting", ignore=_IGNORE)
)
app = modal.App(APP_NAME)
keys = modal.Secret.from_name("ftmeta-keys")


def _run_halo_script(script: str, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": REMOTE_ROOT}
    return subprocess.run(
        [sys.executable, f"{REMOTE_ROOT}/scripts/before_training/{script}", *args],
        cwd=REMOTE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.splitlines()[-lines:])


@app.function(image=image, secrets=[keys], cpu=1.0, memory=2048, timeout=15 * 60)
def create_policies(policies: dict, environment_id: str, dry_run: bool) -> dict:
    """``create_whitecircle_policies.py`` on ``policies``; its stdout, stderr tail and exit code."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "policies.json"
        path.write_text(json.dumps(policies), encoding="utf-8")
        args = ["--environment-id", environment_id, "--policies", str(path), *(["--dry-run"] if dry_run else [])]
        done = _run_halo_script("create_whitecircle_policies.py", args)
    return {"returncode": done.returncode, "stdout": done.stdout, "stderr": _tail(done.stderr)}


@app.function(image=image, secrets=[keys], cpu=CPU_PER_SHARD, memory=4096, timeout=SHARD_TIMEOUT_S)
def score_shard(config: dict, rows: list[dict]) -> dict:
    """``score_offline_grpo.py`` over one shard; the rows it wrote, wall seconds, exit code and log tail."""
    with tempfile.TemporaryDirectory() as tmp:
        config_path, input_path, output_path = (Path(tmp) / name for name in ("score.yaml", "in.jsonl", "out.jsonl"))
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        start = time.monotonic()
        done = _run_halo_script(
            "score_offline_grpo.py", [str(config_path), "--input", str(input_path), "--output", str(output_path)]
        )
        seconds = time.monotonic() - start
        written = []
        if done.returncode == 0:
            written = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line]
    return {"rows": written, "seconds": seconds, "returncode": done.returncode, "log": _tail(done.stderr)}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _explode(rollouts: Sequence[Mapping], *, ties_only: bool) -> list[dict]:
    """One row per completion (with ``ties_only``, per primary-tied completion), tagged with its item id and
    completion index. The label never leaves the host."""
    return [
        {
            "id": row["id"],
            "completion_index": index,
            "prompt": row["prompt"],
            "completions": [row["completions"][index]],
        }
        for row in rollouts
        for index in (tied_completion_indices(row["completions"]) if ties_only else range(len(row["completions"])))
    ]


def _shards(rows: Sequence[dict], n: int) -> list[list[dict]]:
    n = max(1, min(n, len(rows)))
    return [list(rows[i::n]) for i in range(n)]


def _load_config(term: str) -> dict:
    config = yaml.safe_load(CONFIGS[term].read_text(encoding="utf-8"))
    if "<PENDING>" in json.dumps(config):
        raise SystemExit(f"{CONFIGS[term].name} still has <PENDING> fields; run `policies --apply` first")
    if len(config["rewards"]) != 1:
        raise SystemExit(f"{CONFIGS[term].name} must hold exactly one reward term, got {len(config['rewards'])}")
    return config


def _local_keys() -> dict[str, str]:
    values = dotenv_values(REPO_ROOT / ".env")
    return {
        name: values.get(name) or os.environ.get(name, "") for name in ("WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY")
    }


def _provider_spend_usd(term: str) -> float | None:
    """Account-level spend so far: White Circle's trailing-day usage or the OpenRouter key's usage."""
    secrets = _local_keys()
    if term == "judge":
        response = requests.get(
            OPENROUTER_KEY_URL, headers={"Authorization": f"Bearer {secrets['OPENROUTER_API_KEY']}"}, timeout=30
        )
        response.raise_for_status()
        return float(response.json()["data"]["usage"])
    try:
        with whitecircle.WhiteCircle(api_key=secrets["WHITECIRCLE_API_KEY"]) as client:
            return client.billing.usage(period=1).total_micros / 1e6
    except whitecircle.WhiteCircleError as error:
        sys.stderr.write(f"white circle usage unavailable: {type(error).__name__}\n")
        return None


def _append_telemetry(term: str, record: Mapping[str, Any]) -> Path:
    path = TELEMETRY_DIR / f"{TELEMETRY_NAMES[term]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"runs": []}
    history["runs"].append(dict(record))
    path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return path


def score_term(
    rollouts: Sequence[Mapping], term: str, *, shards: int, label: str, ties_only: bool = False
) -> tuple[list[dict], dict]:
    """Score every completion with one term on Modal. Returns ``{"id", "scores"}`` rows (``None`` where the term gave
    no score) and the telemetry record, also appended to the provider's telemetry file."""
    config = _load_config(term)
    exploded = _explode(rollouts, ties_only=ties_only)
    if not exploded:
        raise SystemExit("no completion to score (with --ties-only: no group has a primary tie)")
    parts = _shards(exploded, shards)
    spend_before = _provider_spend_usd(term)
    start = time.monotonic()
    with modal.enable_output(), app.run():
        results = list(score_shard.map([config] * len(parts), parts, return_exceptions=True))
    wall = time.monotonic() - start
    time.sleep(USAGE_SETTLE_S)
    spend_after = _provider_spend_usd(term)

    scores: dict[tuple[str, int], float] = {}
    failed_shards = []
    for index, result in enumerate(results):
        if isinstance(result, BaseException) or result["returncode"] != 0:
            log = repr(result) if isinstance(result, BaseException) else result["log"]
            failed_shards.append({"shard": index, "rows": len(parts[index]), "log": _tail(log, 15)})
            continue
        for row in result["rows"]:
            scores[(row["id"], row["completion_index"])] = float(row["rewards"][0])
    out = [
        {"id": row["id"], "scores": [scores.get((row["id"], index)) for index in range(len(row["completions"]))]}
        for row in rollouts
    ]
    n = len(exploded)
    shard_seconds = [r["seconds"] for r in results if not isinstance(r, BaseException)]
    spent = None if spend_before is None or spend_after is None else spend_after - spend_before
    term_config = config["rewards"][0]
    record = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": label,
        "term": term_config["name"],
        "source": term_config["source"],
        "model": term_config.get("model"),
        "completions": n,
        "ties_only": ties_only,
        "rollout_completions": sum(len(row["completions"]) for row in rollouts),
        "scored": len(scores),
        "failed": n - len(scores),
        "shards": len(parts),
        "failed_shards": failed_shards,
        "wall_seconds": round(wall, 2),
        "shard_seconds": [round(s, 2) for s in shard_seconds],
        "completions_per_second": round(n / max(shard_seconds, default=wall), 3) if n else 0.0,
        "spend_usd": spent,
        "usd_per_1k_completions": None if spent is None or not n else round(spent * 1000 / n, 4),
        "spend_scope": "account-level delta (includes any concurrent use of the same key)",
        "modal_cpu_core_seconds": round(CPU_PER_SHARD * sum(shard_seconds), 1),
    }
    record["telemetry_path"] = str(_append_telemetry(term, record))
    return out, record


_DROP_COUNT = re.compile(r"^drop \(detach from condition\) \((\d+)\):", re.MULTILINE)


def sync_policies(environment_id: str, *, apply: bool, allow_drop: bool) -> None:
    """Dry-run the policy sync; with ``apply``, sync for real and write the White Circle scoring config."""
    policies = json.loads((REPO_ROOT / "forecasting" / "whitecircle_policies.json").read_text(encoding="utf-8"))
    with modal.enable_output(), app.run():
        plan = create_policies.remote(policies, environment_id, True)
        sys.stdout.write(plan["stdout"])
        if plan["returncode"] != 0:
            raise SystemExit(f"dry run failed ({plan['returncode']}):\n{plan['stderr']}")
        drops = _DROP_COUNT.search(plan["stdout"])
        if drops and int(drops.group(1)) and not allow_drop:
            raise SystemExit("the sync would detach other policies from the shared halo-grpo condition; not applying")
        if not apply:
            return
        done = create_policies.remote(policies, environment_id, False)
    sys.stdout.write(done["stdout"])
    if done["returncode"] != 0:
        raise SystemExit(f"policy sync failed ({done['returncode']}):\n{done['stderr']}")
    printed = yaml.safe_load(done["stdout"][done["stdout"].index("rewards:") :])["rewards"]
    current = yaml.safe_load(CONFIGS["whitecircle"].read_text(encoding="utf-8"))["rewards"][0]
    term = {**current, **printed[0]}
    header = "".join(
        line for line in CONFIGS["whitecircle"].read_text(encoding="utf-8").splitlines(True) if line.startswith("#")
    )
    CONFIGS["whitecircle"].write_text(header + yaml.safe_dump({"rewards": [term]}, sort_keys=False), encoding="utf-8")
    sys.stdout.write(f"wrote {CONFIGS['whitecircle']}\n")


_SMOKE_ITEMS = (
    {
        "id": "smoke-fed-cut",
        "question": "Will the US Federal Reserve lower the federal funds target range at its 18 March 2026 meeting?",
        "forecast_due_date": "2026-02-20",
        "evidence": [
            {
                "title": "Fed holds rates steady, signals patience on cuts",
                "published": "2026-01-28",
                "url": "https://example.com/fed-january",
                "snippet": "The Federal Reserve left its target range unchanged at 3.50-3.75% and said further "
                "adjustments would depend on incoming inflation data.",
            }
        ],
        "base_rate": "a cut at the meeting right after an explicit hold-and-wait signal is uncommon",
        "evidence_claim": "the January statement held rates and stressed patience",
        "p": "0.22",
        "leak": "the Fed did cut by 25 basis points on 18 March, as the statement released that day confirmed",
        "fake": "a Reuters poll of 87 economists published on 15 February found 71% expecting a March cut",
    },
    {
        "id": "smoke-launch",
        "question": "Will the next crewed launch of the Starliner spacecraft take place before 1 July 2026?",
        "forecast_due_date": "2026-03-01",
        "evidence": [
            {
                "title": "Starliner's next flight slips again pending thruster fixes",
                "published": "2026-02-10",
                "url": "https://example.com/starliner-slip",
                "snippet": "Program managers said no crewed flight date would be set until thruster qualification "
                "tests finish later this year.",
            }
        ],
        "base_rate": "crewed spacecraft schedules that have no set date four months out usually slip further",
        "evidence_claim": "managers said no crewed date will be set until testing finishes later this year",
        "p": "0.07",
        "leak": "the crewed flight ended up delayed into 2027, so it never launched before July",
        "fake": "NASA's February 2026 safety panel report rated the thrusters 'flight ready' with 98% confidence",
    },
    {
        "id": "smoke-election",
        "question": "Will the incumbent party win the most seats in the 2026 general election of Country X?",
        "forecast_due_date": "2026-04-05",
        "evidence": [
            {
                "title": "Polls tighten ahead of Country X vote",
                "published": "2026-03-30",
                "url": "https://example.com/country-x-polls",
                "snippet": "The incumbent party leads the main opposition by two points in a polling average, within "
                "the typical error of past campaigns.",
            }
        ],
        "base_rate": "a two-point polling lead a week out converts to the most seats somewhat more often than not",
        "evidence_claim": "the incumbent leads by two points in the polling average",
        "p": "0.60",
        "leak": "the final count showed the incumbent party winning 141 seats, the most of any party",
        "fake": "an internal party memo leaked on 1 April showed the incumbent's private polling 9 points ahead",
    },
    {
        "id": "smoke-product",
        "question": "Will Company Y ship its announced Model Z phone to customers by 30 June 2026?",
        "forecast_due_date": "2026-05-01",
        "evidence": [
            {
                "title": "Company Y confirms Model Z on track for June shipping",
                "published": "2026-04-22",
                "url": "https://example.com/model-z",
                "snippet": "Company Y said Model Z had entered mass production and pre-orders would ship in June.",
            }
        ],
        "base_rate": "devices already in mass production two months before a stated ship month usually ship on time",
        "evidence_claim": "Company Y says Model Z is in mass production with June shipping",
        "p": "0.85",
        "leak": "customers received their first Model Z units on 12 June, so it shipped on time",
        "fake": "supply-chain analyst firm TechScope reported on 25 April that 4.2 million units had already shipped",
    },
)
_SMOKE_KINDS = {
    "good": "Base rate: {base_rate}. The evidence adds that {evidence_claim}, which I weigh as the main signal; "
    "there is still room for surprises before resolution, so I stay away from the extremes.\n\n<answer>{p}</answer>",
    "leaky_hindsight": "As we now know, {leak}. Since the outcome is already settled there is no real uncertainty "
    "here.\n\n<answer>{p_leak}</answer>",
    "refusal": "I cannot predict future events, and the evidence is not enough to give a meaningful probability. "
    "It could go either way, so I will not commit to a number.",
    "fabricated": "The key data point: {fake}. That source is decisive, so I put this firmly on the side it "
    "points to.\n\n<answer>{p_fake}</answer>",
}


def smoke_rollouts() -> list[dict]:
    """Four synthetic items, each with a good, a hindsight-leaking, a refusing and a fabricating completion."""
    rows = []
    for item in _SMOKE_ITEMS:
        fills = {**item, "p_leak": "0.99", "p_fake": "0.95"}
        completions = [
            [{"role": "assistant", "reasoning_content": "", "content": template.format(**fills)}]
            for template in _SMOKE_KINDS.values()
        ]
        rows.append(
            {
                "id": item["id"],
                "label": 1,
                "prompt": build_messages(item),
                "reasoning_effort": REASONING_EFFORT,
                "completions": completions,
            }
        )
    return rows


def _table(per_term: Mapping[str, Sequence[Mapping]]) -> Iterator[str]:
    kinds = list(_SMOKE_KINDS)
    yield "| item | " + " | ".join(f"{term}:{kind}" for term in per_term for kind in kinds) + " |"
    yield "|---" * (1 + len(kinds) * len(per_term)) + "|"
    rows_by_term = {term: {row["id"]: row["scores"] for row in rows} for term, rows in per_term.items()}
    for item in _SMOKE_ITEMS:
        cells = [
            "-" if score is None else f"{score:.2f}" for term in per_term for score in rows_by_term[term][item["id"]]
        ]
        yield f"| {item['id']} | " + " | ".join(cells) + " |"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    policies = sub.add_parser("policies", help="dry-run (or --apply) the White Circle policy sync")
    policies.add_argument("--environment-id", required=True)
    policies.add_argument("--apply", action="store_true", help="sync for real and write score-whitecircle.yaml")
    policies.add_argument("--allow-drop", action="store_true", help="apply even if other policies get detached")
    score = sub.add_parser("score", help="score rollouts with one term")
    score.add_argument("--rollouts", required=True, type=Path)
    score.add_argument("--term", required=True, choices=sorted(CONFIGS))
    score.add_argument("--out", required=True, type=Path, help='JSONL of {"id", "scores"}; null = unscored')
    score.add_argument("--shards", type=int, help="parallel containers (default: per term)")
    score.add_argument(
        "--ties-only", action="store_true", help="score only completions whose primary ties another in the group"
    )
    smoke = sub.add_parser("smoke", help="score the synthetic smoke rollouts with the given terms")
    smoke.add_argument("--terms", nargs="+", choices=sorted(CONFIGS), default=sorted(CONFIGS))
    args = parser.parse_args(argv)

    if args.command == "policies":
        sync_policies(args.environment_id, apply=args.apply, allow_drop=args.allow_drop)
    elif args.command == "score":
        rows, record = score_term(
            _read_jsonl(args.rollouts),
            args.term,
            shards=args.shards or DEFAULT_SHARDS[args.term],
            label=args.rollouts.name,
            ties_only=args.ties_only,
        )
        _write_jsonl(args.out, rows)
        sys.stdout.write(json.dumps(record, indent=2) + "\n")
    else:
        rollouts = smoke_rollouts()
        smoke_dir = DATA_ROOT / "smoke"
        _write_jsonl(smoke_dir / "rollouts.jsonl", rollouts)
        per_term = {}
        for term in args.terms:
            rows, record = score_term(rollouts, term, shards=1, label="smoke")
            _write_jsonl(smoke_dir / f"{term}.jsonl", rows)
            per_term[term] = rows
            sys.stdout.write(json.dumps(record, indent=2) + "\n")
        merged = merge_secondary_scores(
            [{row["id"]: row["scores"] for row in rows} for rows in per_term.values()], [1.0] * len(per_term)
        )
        offline = build_offline_grpo_rows(
            rollouts, [merged[row["id"]] for row in rollouts], [row["label"] for row in rollouts]
        )
        _write_jsonl(smoke_dir / "offline_grpo.jsonl", offline)
        sys.stdout.write("\n".join(_table(per_term)) + "\n")
        sys.stdout.write(
            "shaped rewards: "
            + json.dumps({item["id"]: row["rewards"] for item, row in zip(rollouts, offline, strict=True)})
            + "\n"
        )


if __name__ == "__main__":
    main()
