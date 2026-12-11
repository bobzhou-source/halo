"""The nli4ct_p items: the SemEval-2024 Task 2 (NLI4CT) test statements with their gold labels, each premise
rendered from the cited section of its clinical trial reports, at a pinned commit."""

import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.clinical_framing.sources.git_repos import get_git_blob
from scripts.clinical_framing.sources.items import clean_text, word_count

DATASET = "nli4ct_p"
REPO_URL = "https://github.com/ai-systems/Task-2-SemEval-2024"
COMMIT = "7f32fa6c7db43e577f22e9fc6c28eef1cc6d223e"
# Relative to the raw directory; TRAINING_DIR holds training_data.zip extracted (train.json, dev.json, CT json/).
REPO_DIR = Path("nli4ct_p/Task-2-SemEval-2024")
TRAINING_DIR = Path("nli4ct_p/training_data")
TRAINING_ZIP = "training_data.zip"
LABEL_MAP = {"Entailment": "ENTAILMENT", "Contradiction": "CONTRADICTION"}


def _render_section(label: str, section_id: str, lines: list[str]) -> str:
    return f"{label} trial — {section_id}:\n" + "\n".join(lines)


def _read_trials(repo: Path) -> dict[str, dict[str, Any]]:
    """Clinical trial records of the committed ``training_data.zip``, keyed by NCT id."""
    with zipfile.ZipFile(io.BytesIO(get_git_blob(repo, COMMIT, TRAINING_ZIP))) as zf:
        return {
            name.removeprefix("CT json/").removesuffix(".json"): json.loads(zf.read(name))
            for name in zf.namelist()
            if name.startswith("CT json/NCT") and name.endswith(".json")
        }


def build_nli4ct_p_items(raw: Path) -> list[dict[str, Any]]:
    """One item per ``gold_test.json`` statement whose type, trials and section are consistent and non-empty."""
    repo = raw / REPO_DIR
    gold = json.loads(get_git_blob(repo, COMMIT, "gold_test.json"))
    trials = _read_trials(repo)
    items = []
    for uuid in sorted(gold):
        g = gold[uuid]
        section, kind = g["Section_id"], g["Type"]
        primary, secondary = g["Primary_id"], g.get("Secondary_id")
        if (kind == "Comparison" and not secondary) or (kind == "Single" and secondary):
            continue
        ids = [primary] + ([secondary] if kind == "Comparison" else [])
        if any(t not in trials or not trials[t].get(section) for t in ids):
            continue
        premise = _render_section("Primary", section, trials[primary][section])
        if kind == "Comparison":
            premise += "\n\n" + _render_section("Secondary", section, trials[secondary][section])
        premise = clean_text(premise)
        statement = clean_text(g["Statement"])
        if not statement:
            continue
        causal = g.get("Causal_type")
        orig = causal[1] if causal else None
        items.append(
            {
                "dataset": DATASET,
                "item_id": f"{DATASET}:{uuid}",
                "question": statement,
                "label_space": ["ENTAILMENT", "CONTRADICTION"],
                "contexts": {"premise": premise},
                "gold": {"premise": LABEL_MAP[g["Label"]]},
                "meta": {
                    "uuid": uuid,
                    "type": kind,
                    "section_id": section,
                    "primary_id": primary,
                    "secondary_id": secondary if kind == "Comparison" else None,
                    "intervention": g.get("Intervention"),
                    "causal_type": causal[0] if causal else None,
                    "orig_uuid": orig,
                    "is_original": causal is None,
                    "orig_label": LABEL_MAP[gold[orig]["Label"]] if orig in gold else None,
                    "label_flipped": (gold[orig]["Label"] != g["Label"]) if orig in gold else None,
                    "n_variants": None,
                    "premise_words": word_count(premise),
                },
            }
        )
    variants: defaultdict[str, int] = defaultdict(int)
    for it in items:
        if it["meta"]["orig_uuid"] is not None:
            variants[it["meta"]["orig_uuid"]] += 1
    for it in items:
        if it["meta"]["is_original"]:
            it["meta"]["n_variants"] = variants[it["meta"]["uuid"]]
    return items
